import numpy as np
from alz_prog_net.eval import evaluate_model
from experiments.evaluation.calibration import CalibrationAndUncertaintyAnalyzer

class ParticipantClusterBootstrap:
    """
    Non-parametric cluster bootstrap resampling unique participants (RID) with
    replacement to preserve intra-participant longitudinal correlation.
    """

    def __init__(
        self,
        n_bootstrap: int = 1000,
        ci_level: float = 0.95,
        random_state: int = 42,
        n_calibration_bins: int = 10,
    ):
        self.n_bootstrap = n_bootstrap
        self.ci_level = ci_level
        self.random_state = random_state
        self.n_calibration_bins = n_calibration_bins

    @staticmethod
    def _flatten_numeric_dict(d: dict, prefix: str = "") -> dict[str, float]:
        flat = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                flat.update(ParticipantClusterBootstrap._flatten_numeric_dict(v, key))
            elif isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
                if np.isfinite(v):
                    flat[key] = float(v)
        return flat

    def run(
        self,
        y_true: np.ndarray,
        y_prob_members: np.ndarray,
        participant_ids: np.ndarray,
        horizons: tuple[str, ...] = ("T0", "T6", "T12", "T24"),
    ) -> dict:
        """
        y_true:          (N, H, C)
        y_prob_members:  (M, N, H, C)
        participant_ids: (N,) unique participant identifier per row
        """
        rng = np.random.default_rng(self.random_state)
        participant_ids = np.asarray(participant_ids)
        unique_participants = np.unique(participant_ids)
        n_participants = len(unique_participants)

        # Map each participant to their row indices once for fast resampling
        participant_to_rows = {
            pid: np.where(participant_ids == pid)[0]
            for pid in unique_participants
        }

        def _compute_all_metrics(yt: np.ndarray, ym: np.ndarray) -> dict[str, float]:
            yp_mean = np.mean(ym, axis=0)
            base_eval = evaluate_model(yt, yp_mean)
            flat = self._flatten_numeric_dict(base_eval)

            # Overall calibration metrics
            ece_all, _ = CalibrationAndUncertaintyAnalyzer.compute_ece(
                yt, yp_mean, n_bins=self.n_calibration_bins
            )
            brier_nll = CalibrationAndUncertaintyAnalyzer.compute_brier_and_nll(
                yt, yp_mean
            )
            flat["calibration.ece_overall"] = ece_all
            flat["calibration.brier_overall"] = brier_nll["brier_score"]
            flat["calibration.nll_overall"] = brier_nll["nll"]

            # Horizon-specific calibration metrics
            for h_idx, h_name in enumerate(horizons[: yt.shape[1]]):
                h_ece, _ = CalibrationAndUncertaintyAnalyzer.compute_ece(
                    yt[:, h_idx : h_idx + 1, :],
                    yp_mean[:, h_idx : h_idx + 1, :],
                    n_bins=self.n_calibration_bins,
                )
                h_bn = CalibrationAndUncertaintyAnalyzer.compute_brier_and_nll(
                    yt[:, h_idx : h_idx + 1, :],
                    yp_mean[:, h_idx : h_idx + 1, :],
                )
                flat[f"calibration.{h_name}.ece"] = h_ece
                flat[f"calibration.{h_name}.brier"] = h_bn["brier_score"]
                flat[f"calibration.{h_name}.nll"] = h_bn["nll"]

            # Disagreement vs. prediction error link
            dis_link = CalibrationAndUncertaintyAnalyzer.evaluate_disagreement_error_link(
                yt, ym, horizons=horizons
            )
            flat["uncertainty.spearman_sd_vs_brier"] = dis_link["overall"]["spearman_sd_vs_brier"]
            flat["uncertainty.spearman_sd_vs_nll"] = dis_link["overall"]["spearman_sd_vs_nll"]
            flat["uncertainty.spearman_mi_vs_brier"] = dis_link["overall"]["spearman_mi_vs_brier"]
            flat["uncertainty.error_detection_auroc_sd"] = dis_link["overall"]["error_detection_auroc_sd"]
            flat["uncertainty.error_detection_auroc_mi"] = dis_link["overall"]["error_detection_auroc_mi"]

            return flat

        point_estimates = _compute_all_metrics(y_true, y_prob_members)
        boot_samples: dict[str, list[float]] = {k: [] for k in point_estimates}

        for _ in range(self.n_bootstrap):
            sampled_pids = rng.choice(
                unique_participants, size=n_participants, replace=True
            )
            boot_row_idx = np.concatenate([participant_to_rows[pid] for pid in sampled_pids])

            yt_b = y_true[boot_row_idx]
            ym_b = y_prob_members[:, boot_row_idx, :, :]

            try:
                metrics_b = _compute_all_metrics(yt_b, ym_b)
                for k, v in metrics_b.items():
                    if k in boot_samples and np.isfinite(v):
                        boot_samples[k].append(v)
            except ValueError:
                # Skip degenerate bootstrap draw if a rare class is absent
                continue

        alpha = 1.0 - self.ci_level
        lower_q = 100.0 * (alpha / 2.0)
        upper_q = 100.0 * (1.0 - alpha / 2.0)

        summary = {
            "resampling_unit": "participant",
            "n_unique_participants": int(n_participants),
            "n_total_visits": int(len(participant_ids)),
            "n_bootstrap_replicates": int(self.n_bootstrap),
            "ci_level": float(self.ci_level),
            "metrics": {},
        }

        for k, est in point_estimates.items():
            vals = np.asarray(boot_samples[k], dtype=np.float64)
            if len(vals) > 10:
                ci_low = float(np.percentile(vals, lower_q))
                ci_high = float(np.percentile(vals, upper_q))
                boot_se = float(np.std(vals, ddof=1))
            else:
                ci_low, ci_high, boot_se = float("nan"), float("nan"), float("nan")

            summary["metrics"][k] = {
                "estimate": float(est),
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "bootstrap_se": boot_se,
                "formatted": f"{est:.4f} ({ci_low:.4f}, {ci_high:.4f})",
            }

        return summary