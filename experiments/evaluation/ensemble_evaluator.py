from pathlib import Path
import gc
import json
import joblib
import keras
import math
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from alz_prog_net.model import AlzProgNet
from alz_prog_net.loss import LongitudinalTransitionLoss

from alz_prog_net.eval import evaluate_model
from alz_prog_net.metrics import grouped_categorical_accuracy
from utils import split_modalities
from visualizer.adpg import adpg_visualizer

from experiments.evaluation.calibration import TrajectoryCalibrator, CalibrationAndUncertaintyAnalyzer
from experiments.evaluation.bootstrap import ParticipantClusterBootstrap
from utils import set_pub_style

class EnsembleEvaluator:
    """
    Evaluates a 10-fold ensemble in both uncalibrated and temperature-scaled
    calibrated regimes, performs participant-level cluster bootstrapping,
    analyzes ensemble disagreement vs. prediction error, and exports plots.
    """

    def __init__(self, config: dict):
        self.config = config
        self.run_name = config["name"]
        self.model_path = Path(config["model_path"])
        self.pipeline_path = Path(config["preprocessing_path"])
        self.modalities = config["modalities"]
        self.n_folds = config.get("n_folds", 10)
        self.horizons = tuple(config.get("horizons", ("T0", "T6", "T12", "T24")))

        self.run_calibration = config.get("run_calibration", True)
        self.calibration_mode = config.get("calibration_mode", "horizon")
        self.calibration_scope = config.get("calibration_scope", "shared")
        self.temp_bounds = tuple(config.get("temp_bounds", (0.05, 10.0)))
        self.n_calibration_bins = config.get("n_calibration_bins", 10)

        self.n_bootstrap = config.get("n_bootstrap", 1000)
        self.ci_level = config.get("ci_level", 0.95)
        self.bootstrap_seed = config.get("bootstrap_seed", 42)
        self.save_trajectory_figures = config.get("save_trajectory_figures", True)

        base_results = Path(config.get("results_dir", "results"))
        self.results_dir = base_results / f"ensembled_{self.run_name}"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.paper_figures = config.get("paper_figures", [])
        self.paper_figure_cols = config.get("paper_figure_cols", 4)

        set_pub_style()

    # ------------------------------------------------------------------
    # Reconstruct exact CV validation splits from training pool
    # ------------------------------------------------------------------
    def _get_cv_val_splits(
        self,
        X_train,
        y_train: np.ndarray,
        y_stable_train: np.ndarray,
        groups_train: np.ndarray,
        random_state: int,
    ) -> list[tuple]:
        splitter = StratifiedGroupKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=random_state,
        )
        return [
            (X_train.iloc[val_idx], y_train[val_idx])
            for _, val_idx in splitter.split(X_train, y_stable_train, groups_train)
        ]

    # ------------------------------------------------------------------
    # Fit shared OOF temperature vector T=(T0, T6, T12, T24)
    # ------------------------------------------------------------------
    def _fit_shared_calibrator(self, val_splits: list[tuple]) -> TrajectoryCalibrator:
        print(
            f"Fitting shared '{self.calibration_mode}' temperature scaling "
            f"across {self.n_folds} out-of-fold validation splits..."
        )
        oof_probs, oof_targets = [], []

        for fold_idx, (X_val, y_val) in enumerate(val_splits):
            pipe = joblib.load(self.pipeline_path / f"fold_{fold_idx}_pipeline.joblib")
            X_val_mod = split_modalities(pipe.transform(X_val), self.modalities)

            model = None
            out = None
            try:
                model = keras.models.load_model(
                    self.model_path / f"model_{fold_idx}.keras",
                    compile=False,
                )
                out = model(X_val_mod, training=False, return_details=False)
                probs = out["predictions"].numpy() if isinstance(out, dict) else out.numpy()
                oof_probs.append(probs)
                oof_targets.append(np.stack(y_val[:, 0]))
            finally:
                del out
                del model
                keras.backend.clear_session()
                gc.collect()

        calibrator = TrajectoryCalibrator(
            mode=self.calibration_mode,
            temp_bounds=self.temp_bounds,
        ).fit(
            np.concatenate(oof_probs, axis=0),
            np.concatenate(oof_targets, axis=0),
        )
        print(f"Learned OOF temperatures {self.horizons}: {calibrator.temperatures_.round(4)}")
        return calibrator

    # ------------------------------------------------------------------
    # Single-fold inference (returns BOTH uncalibrated and calibrated)
    # ------------------------------------------------------------------
    def _process_fold(
        self,
        fold_idx: int,
        X_test,
        y_test: np.ndarray,
        y_stable: np.ndarray,
        shared_calibrator: TrajectoryCalibrator | None = None,
        val_split: tuple | None = None,
    ) -> dict:
        pipe = joblib.load(self.pipeline_path / f"fold_{fold_idx}_pipeline.joblib")
        X_test_modalities = split_modalities(pipe.transform(X_test), self.modalities)

        model_file = self.model_path / f"model_{fold_idx}.keras"
        model = None
        output = None

        try:
            model = keras.models.load_model(
                model_file,
                compile=True,
                custom_objects={
                    "grouped_categorical_accuracy": [grouped_categorical_accuracy]
                },
            )

            output = model(
                X_test_modalities,
                training=False,
                return_details=True,
            )

            y_pred_uncal = output["predictions"].numpy()
            y_true = np.stack(y_test[:, 0])

            # Calibrated predictions
            fold_temps = [1.0] * y_pred_uncal.shape[1]
            if self.run_calibration:
                if shared_calibrator is not None:
                    active_cal = shared_calibrator
                elif val_split is not None:
                    X_val, y_val = val_split
                    X_val_mod = split_modalities(pipe.transform(X_val), self.modalities)
                    val_out = model(X_val_mod, training=False, return_details=False)
                    val_probs = (
                        val_out["predictions"].numpy()
                        if isinstance(val_out, dict)
                        else val_out.numpy()
                    )
                    active_cal = TrajectoryCalibrator(
                        mode=self.calibration_mode,
                        temp_bounds=self.temp_bounds,
                    ).fit(val_probs, np.stack(y_val[:, 0]))
                else:
                    raise ValueError(
                        "run_calibration=True requires either shared_calibrator or val_split."
                    )

                y_pred_cal = active_cal.transform(y_pred_uncal)
                fold_temps = active_cal.temperatures_.tolist()
            else:
                y_pred_cal = y_pred_uncal.copy()

            # Attention & gating diagnostics
            attention_weights = np.asarray(output["attention_weights"])
            stable_mask = np.asarray(y_stable).astype(bool)

            attention_weights_stable = attention_weights[stable_mask].mean(axis=0)
            attention_weights_converter = attention_weights[~stable_mask].mean(axis=0)

            residual_scale = [
                np.asarray(level[0]).tolist() if level else None
                for level in output["residual_scales"]
            ]

            gate_stable = [
                time.numpy()[stable_mask].mean(axis=0).tolist()
                if time.numpy().size > 0
                else []
                for level in output["gates"]
                for time in level
            ]

            gate_converter = [
                time.numpy()[~stable_mask].mean(axis=0).tolist()
                if time.numpy().size > 0
                else []
                for level in output["gates"]
                for time in level
            ]

            delta_magnitude_stable = [
                time.numpy()[stable_mask].mean(axis=0).tolist()
                if time.numpy().size > 0
                else []
                for level in output["delta_magnitudes"]
                for time in level
            ]

            delta_magnitude_converter = [
                time.numpy()[~stable_mask].mean(axis=0).tolist()
                if time.numpy().size > 0
                else []
                for level in output["delta_magnitudes"]
                for time in level
            ]

            loss_fn = model.loss["predictions"]
            if isinstance(loss_fn.class_weights, dict):
                class_weights = loss_fn.class_weights
                if class_weights.get("class_name"):
                    class_weights = class_weights["config"]["value"]
                loss_fn.class_weights = class_weights

            subject_loss_uncal = loss_fn.call(y_true, y_pred_uncal).numpy()
            subject_loss_cal = loss_fn.call(y_true, y_pred_cal).numpy()

            return {
                "temperatures": fold_temps,
                "predictions_uncalibrated": y_pred_uncal.tolist(),
                "predictions_calibrated": y_pred_cal.tolist(),
                "attention_weights_stable": attention_weights_stable.tolist(),
                "attention_weights_converter": attention_weights_converter.tolist(),
                "residual_scale": residual_scale,
                "gate_stable": gate_stable,
                "gate_converter": gate_converter,
                "delta_magnitude_stable": delta_magnitude_stable,
                "delta_magnitude_converter": delta_magnitude_converter,
                "participant_loss_uncalibrated": subject_loss_uncal.tolist(),
                "participant_loss_calibrated": subject_loss_cal.tolist(),
                "participant_loss_stable": subject_loss_cal[stable_mask].mean(axis=0).tolist(),
                "participant_loss_converter": subject_loss_cal[~stable_mask].mean(axis=0).tolist(),
            }

        finally:
            del output
            del model
            keras.backend.clear_session()
            gc.collect()

    # ------------------------------------------------------------------
    # Calibration Reliability Diagram (Uncalibrated vs. Calibrated)
    # ------------------------------------------------------------------
    def _plot_calibration_curves(
        self,
        y_true: np.ndarray,
        y_prob_uncal: np.ndarray,
        y_prob_cal: np.ndarray,
    ) -> dict:
        n_horizons = y_true.shape[1]
        fig, axes = plt.subplots(
            2, n_horizons + 1,
            figsize=(4.2 * (n_horizons + 1), 6.5),
            gridspec_kw={"height_ratios": [3, 1]},
        )

        panels = [("Overall", y_true, y_prob_uncal, y_prob_cal)]
        for h_idx, h_name in enumerate(self.horizons[:n_horizons]):
            panels.append(
                (
                    h_name,
                    y_true[:, h_idx : h_idx + 1, :],
                    y_prob_uncal[:, h_idx : h_idx + 1, :],
                    y_prob_cal[:, h_idx : h_idx + 1, :],
                )
            )

        calibration_summary = {}

        for col, (title, yt, p_uncal, p_cal) in enumerate(panels):
            ece_u, bins_u = CalibrationAndUncertaintyAnalyzer.compute_ece(
                yt, p_uncal, n_bins=self.n_calibration_bins
            )
            ece_c, bins_c = CalibrationAndUncertaintyAnalyzer.compute_ece(
                yt, p_cal, n_bins=self.n_calibration_bins
            )
            bn_u = CalibrationAndUncertaintyAnalyzer.compute_brier_and_nll(yt, p_uncal)
            bn_c = CalibrationAndUncertaintyAnalyzer.compute_brier_and_nll(yt, p_cal)

            calibration_summary[title] = {
                "uncalibrated": {"ece": ece_u, **bn_u, "bins": bins_u},
                "calibrated": {"ece": ece_c, **bn_c, "bins": bins_c},
            }

            ax_top = axes[0, col]
            ax_bot = axes[1, col]

            ax_top.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")

            conf_u = np.asarray(bins_u["bin_confidence"])
            acc_u = np.asarray(bins_u["bin_accuracy"])
            valid_u = ~np.isnan(conf_u)
            ax_top.plot(
                conf_u[valid_u],
                acc_u[valid_u],
                "o-",
                color="#d95f02",
                lw=1.8,
                label=f"Uncalibrated (ECE={ece_u:.3f})",
            )

            conf_c = np.asarray(bins_c["bin_confidence"])
            acc_c = np.asarray(bins_c["bin_accuracy"])
            valid_c = ~np.isnan(conf_c)
            ax_top.plot(
                conf_c[valid_c],
                acc_c[valid_c],
                "s-",
                color="#1b9e77",
                lw=1.8,
                label=f"Calibrated (ECE={ece_c:.3f})",
            )

            ax_top.set_title(
                f"{title}\nBrier: {bn_u['brier_score']:.3f} -> {bn_c['brier_score']:.3f}",
                fontsize=10,
            )
            ax_top.set_xlim(0.3, 1.0)
            ax_top.set_ylim(0.0, 1.05)
            ax_top.grid(True, alpha=0.25)
            ax_top.legend(loc="lower right", fontsize=7.5)
            if col == 0:
                ax_top.set_ylabel("Observed Empirical Accuracy")

            # Confidence histogram on bottom row
            edges = np.asarray(bins_c["bin_edges"])
            centers = 0.5 * (edges[:-1] + edges[1:])
            width = (edges[1] - edges[0]) * 0.42
            ax_bot.bar(
                centers - width / 2,
                bins_u["bin_counts"],
                width=width,
                color="#d95f02",
                alpha=0.75,
                label="Uncalibrated",
            )
            ax_bot.bar(
                centers + width / 2,
                bins_c["bin_counts"],
                width=width,
                color="#1b9e77",
                alpha=0.75,
                label="Calibrated",
            )
            ax_bot.set_xlim(0.3, 1.0)
            ax_bot.set_xlabel("Predicted Confidence")
            ax_bot.grid(True, alpha=0.25)
            if col == 0:
                ax_bot.set_ylabel("Visits")

        fig.tight_layout()

        fig_path = self.results_dir / "calibration_reliability_plot.png"
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")

        pdf_path = self.results_dir / "calibration_reliability_plot.pdf"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")

        plt.close(fig)

        return calibration_summary

    # ------------------------------------------------------------------
    # Ensemble Disagreement vs. Prediction Error Plot
    # ------------------------------------------------------------------
    def _plot_disagreement_vs_error(
        self,
        y_true: np.ndarray,
        y_members_cal: np.ndarray,
        disagreement_stats: dict,
    ) -> None:
        mask = TrajectoryCalibrator.valid_mask(y_true)
        p_mean = np.mean(y_members_cal, axis=0)
        dis = CalibrationAndUncertaintyAnalyzer.compute_ensemble_disagreement(y_members_cal)

        sd_vals = dis["mean_sd"][mask]
        brier_vals = np.sum((p_mean - y_true) ** 2, axis=-1)[mask]
        is_err = (np.argmax(p_mean, axis=-1) != np.argmax(y_true, axis=-1))[mask]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        # Panel A: Binned Ensemble Disagreement vs. Brier Error
        quantiles = np.quantile(sd_vals, np.linspace(0, 1, 11))
        bin_x, bin_y, bin_se = [], [], []
        for q_i in range(10):
            if q_i == 0:
                sel = (sd_vals >= quantiles[q_i]) & (sd_vals <= quantiles[q_i + 1])
            else:
                sel = (sd_vals > quantiles[q_i]) & (sd_vals <= quantiles[q_i + 1])
            if np.sum(sel) > 0:
                bin_x.append(np.mean(sd_vals[sel]))
                bin_y.append(np.mean(brier_vals[sel]))
                bin_se.append(np.std(brier_vals[sel]) / np.sqrt(np.sum(sel)))

        rho = disagreement_stats["overall"]["spearman_sd_vs_brier"]
        pval = disagreement_stats["overall"]["spearman_sd_vs_brier_pvalue"]
        axes[0].errorbar(bin_x, bin_y, yerr=bin_se, fmt="o-", color="#2b5c8f", capsize=3)
        axes[0].set_xlabel("Ensemble Disagreement (Mean Predictive SD)")
        axes[0].set_ylabel("Mean Brier Prediction Error")
        axes[0].set_title(f"Disagreement vs. Brier Error\nSpearman r = {rho:.3f} (p = {pval:.2e})")
        axes[0].grid(True, alpha=0.25)

        # Panel B: Disagreement Distribution for Correct vs. Incorrect Predictions
        correct_sd = sd_vals[~is_err]
        wrong_sd = sd_vals[is_err]
        auroc_err = disagreement_stats["overall"]["error_detection_auroc_sd"]
        bp = axes[1].boxplot(
            [correct_sd, wrong_sd],
            tick_labels=[
                f"Correct\n(n={len(correct_sd)})",
                f"Incorrect\n(n={len(wrong_sd)})",
            ],
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#172554", linewidth=2)
        )
        for patch, color in zip(bp["boxes"], ["#1b9e77", "#d95f02"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        axes[1].set_ylabel("Ensemble Disagreement (Mean Predictive SD)")
        axes[1].set_title(f"Disagreement by Classification Outcome\nError Detection AUROC = {auroc_err:.3f}")
        axes[1].grid(True, alpha=0.25)

        # Panel C: Selective Prediction Risk-Coverage Curve
        order = np.argsort(sd_vals)
        coverages = np.linspace(0.2, 1.0, 17)
        brier_cov, err_cov = [], []
        for cov in coverages:
            k = max(1, int(np.floor(cov * len(order))))
            idx = order[:k]
            brier_cov.append(np.mean(brier_vals[idx]))
            err_cov.append(np.mean(is_err[idx]))

        ax_c1 = axes[2]
        ax_c2 = ax_c1.twinx()
        ax_c2.spines["right"].set_visible(True)
        ax_c2.spines["top"].set_visible(True)
        ax_c2.spines["right"].set_color("black")  # or "#d95f02" to match the y-axis label
        ax_c2.spines["right"].set_linewidth(0.8)  # match default spine width
        l1 = ax_c1.plot(coverages * 100, brier_cov, "o-", color="#2b5c8f", label="Brier Error")
        l2 = ax_c2.plot(coverages * 100, err_cov, "s--", color="#d95f02", label="Error Rate")
        ax_c1.set_xlabel("Participant-Visit Coverage (% Retained)")
        ax_c1.set_ylabel("Brier Prediction Error", color="#2b5c8f")
        ax_c2.set_ylabel("Misclassification Rate", color="#d95f02")
        ax_c1.set_title("Selective Prediction (Abstaining High Disagreement)")
        ax_c1.grid(True, alpha=0.25)
        lines = l1 + l2
        ax_c1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8)

        fig.tight_layout()
        fig_path = self.results_dir / "ensemble_disagreement_vs_error.png"
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")

        pdf_path = self.results_dir / "ensemble_disagreement_vs_error.pdf"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Full Dual Evaluation (Uncalibrated + Calibrated + Cluster Bootstrap)
    # ------------------------------------------------------------------
    def evaluate(
        self,
        X_test,
        y_test: np.ndarray,
        y_stable: np.ndarray,
        metadata_test,
        groups_test: np.ndarray | None = None,
        X_train=None,
        y_train: np.ndarray | None = None,
        y_stable_train: np.ndarray | None = None,
        groups_train: np.ndarray | None = None,
        random_state: int = 42,
    ) -> dict:
        # Resolve participant IDs for cluster bootstrap
        if groups_test is not None:
            participant_ids = np.asarray(groups_test)
        elif "RID" in metadata_test.columns:
            participant_ids = metadata_test["RID"].to_numpy()
        else:
            raise ValueError("Participant IDs (groups_test or metadata_test['RID']) are required.")

        # Fit shared OOF temperature calibrator if enabled
        val_splits = None
        shared_calibrator = None
        if self.run_calibration:
            if any(v is None for v in (X_train, y_train, y_stable_train, groups_train)):
                raise ValueError(
                    "X_train, y_train, y_stable_train, and groups_train are required "
                    "for out-of-fold temperature calibration."
                )
            val_splits = self._get_cv_val_splits(
                X_train, y_train, y_stable_train, groups_train, random_state
            )
            if self.calibration_scope == "shared":
                shared_calibrator = self._fit_shared_calibrator(val_splits)

        uncal_members = []
        cal_members = []
        fold_temperatures = []

        for index in range(self.n_folds):
            print(f"Evaluating fold model {index} (uncalibrated + calibrated)...")
            result = self._process_fold(
                fold_idx=index,
                X_test=X_test,
                y_test=y_test,
                y_stable=y_stable,
                shared_calibrator=shared_calibrator,
                val_split=val_splits[index] if val_splits is not None else None,
            )

            uncal_members.append(np.asarray(result["predictions_uncalibrated"]))
            cal_members.append(np.asarray(result["predictions_calibrated"]))
            fold_temperatures.append(result["temperatures"])

            details_path = self.results_dir / f"model_details_test_set_{index}.json"
            with open(details_path, "w") as f:
                json.dump(result, f, indent=2)

        # Stack member trajectories: shape (n_models, n_visits, n_horizons, n_classes)
        y_members_uncal = np.stack(uncal_members, axis=0)
        y_members_cal = np.stack(cal_members, axis=0)

        y_mean_uncal = np.mean(y_members_uncal, axis=0)
        y_sd_uncal = np.std(y_members_uncal, axis=0)

        y_mean_cal = np.mean(y_members_cal, axis=0)
        y_sd_cal = np.std(y_members_cal, axis=0)

        y_test_stacked = np.stack(y_test[:, 0])

        # 1. Standard point metrics for both regimes
        eval_uncal = evaluate_model(y_test_stacked, y_mean_uncal, metadata_test)
        eval_cal = evaluate_model(y_test_stacked, y_mean_cal, metadata_test)

        # 2. Calibration reliability plots & binned tables
        calibration_curves = self._plot_calibration_curves(
            y_test_stacked, y_mean_uncal, y_mean_cal
        )

        # 3. Ensemble disagreement vs. prediction error analysis
        disagreement_uncal = CalibrationAndUncertaintyAnalyzer.evaluate_disagreement_error_link(
            y_test_stacked, y_members_uncal, horizons=self.horizons
        )
        disagreement_cal = CalibrationAndUncertaintyAnalyzer.evaluate_disagreement_error_link(
            y_test_stacked, y_members_cal, horizons=self.horizons
        )
        self._plot_disagreement_vs_error(
            y_test_stacked, y_members_cal, disagreement_cal
        )

        # 4. Participant-level cluster bootstrap confidence intervals
        print(
            f"Running participant-level cluster bootstrap "
            f"(B={self.n_bootstrap}, unique participants={len(np.unique(participant_ids))})..."
        )
        bootstrapper = ParticipantClusterBootstrap(
            n_bootstrap=self.n_bootstrap,
            ci_level=self.ci_level,
            random_state=self.bootstrap_seed,
            n_calibration_bins=self.n_calibration_bins,
        )

        bootstrap_uncal = bootstrapper.run(
            y_test_stacked, y_members_uncal, participant_ids, horizons=self.horizons
        )
        bootstrap_cal = bootstrapper.run(
            y_test_stacked, y_members_cal, participant_ids, horizons=self.horizons
        )

        # Save consolidated evaluation report
        full_report = {
            "cohort_summary": {
                "resampling_unit": "participant",
                "n_unique_participants": int(len(np.unique(participant_ids))),
                "n_total_visits": int(len(participant_ids)),
                "horizons": list(self.horizons),
            },
            "calibration_config": {
                "enabled": self.run_calibration,
                "mode": self.calibration_mode,
                "scope": self.calibration_scope,
                "temperatures_per_fold": fold_temperatures,
            },
            "uncalibrated": {
                "point_metrics": eval_uncal,
                "cluster_bootstrap_ci": bootstrap_uncal,
                "disagreement_vs_error": disagreement_uncal,
            },
            "calibrated": {
                "point_metrics": eval_cal,
                "cluster_bootstrap_ci": bootstrap_cal,
                "disagreement_vs_error": disagreement_cal,
            },
            "calibration_reliability_curves": calibration_curves,
        }

        result_path = self.results_dir / "result_test_set_ensemble.json"
        with open(result_path, "w") as f:
            json.dump(full_report, f, indent=2)

        # 5. Individual participant trajectory figures (calibrated mean & SD)
        if self.save_trajectory_figures:
            self._render_trajectories(
                y_test_stacked, y_mean_cal, y_sd_cal, metadata_test
            )

        if self.paper_figures:
            self._render_paper_figures(
                y_test_stacked, y_mean_cal, y_sd_cal, metadata_test
            )

        print("\nEvaluation complete.")
        print(f"Consolidated report:   {result_path}")
        print(f"Calibration plot:      {self.results_dir / 'calibration_reliability_plot.png'}")
        print(f"Disagreement vs error: {self.results_dir / 'ensemble_disagreement_vs_error.png'}")

        return full_report

    def _render_trajectories(
        self,
        y_true: np.ndarray,
        y_pred_mean: np.ndarray,
        y_pred_sd: np.ndarray,
        metadata_test,
    ) -> None:
        for index, (_, row) in enumerate(metadata_test.iterrows()):
            rid = row["RID"]
            viscode = row["VISCODE"]

            fig, _ = adpg_visualizer(
                y_true[index],
                y_pred_mean[index],
                y_pred_sd[index],
                rid,
                viscode,
            )

            fig_path = self.results_dir / f"figure_{index}_RID_{rid}_{viscode}.png"
            fig.savefig(fig_path, dpi=300, bbox_inches="tight")
            plt.close(fig)

    def _render_paper_figures(
        self,
        y_true: np.ndarray,
        y_pred_mean: np.ndarray,
        y_pred_sd: np.ndarray,
        metadata_test,
    ) -> None:
        lookup = {
            (str(row["RID"]), str(row["VISCODE"])): idx
            for idx, (_, row) in enumerate(metadata_test.iterrows())
        }

        n_cols = self.paper_figure_cols

        for group in self.paper_figures:
            name = group["name"]
            samples = group.get("samples", [])
            if not samples:
                continue

            n_rows = math.ceil(len(samples) / n_cols)
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(6 * n_cols, 5.2 * n_rows),
                squeeze=False,
            )

            for i, (rid, viscode) in enumerate(samples):
                r, c = divmod(i, n_cols)
                ax = axes[r, c]
                idx = lookup.get((str(rid), str(viscode)))

                if idx is None:
                    print(
                        f"Warning: Sample (RID={rid}, VISCODE={viscode}) "
                        f"not found in metadata_test."
                    )
                    ax.axis("off")
                    continue

                adpg_visualizer(
                    y_true[idx],
                    y_pred_mean[idx],
                    y_pred_sd[idx],
                    rid,
                    viscode,
                    ax=ax,
                    show_row_labels=(c == 0),
                )

            for i in range(len(samples), n_rows * n_cols):
                r, c = divmod(i, n_cols)
                axes[r, c].axis("off")

            title = group.get("title")
            if title:
                fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)

            fig.subplots_adjust(wspace=0.30, hspace=0.68)
            png_path = self.results_dir / f"paper_figure_{name}.png"
            pdf_path = self.results_dir / f"paper_figure_{name}.pdf"
            fig.savefig(png_path, dpi=300, bbox_inches="tight")
            fig.savefig(pdf_path, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved paper figure ({len(samples)} samples): {png_path}")