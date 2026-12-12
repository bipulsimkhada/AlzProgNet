import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

# =====================================================================
# 1. Trajectory Temperature Scaling Calibrator
# =====================================================================

class TrajectoryCalibrator:
    """
    Post-hoc temperature scaling for longitudinal (N, H, C) probability
    trajectories using bounded Brent optimization (minimize_scalar).
    """

    def __init__(
        self,
        mode: str = "horizon",
        temp_bounds: tuple[float, float] = (0.05, 10.0),
    ):
        if mode not in {"scalar", "horizon"}:
            raise ValueError(f"Unsupported calibration mode: {mode}")
        self.mode = mode
        self.temp_bounds = temp_bounds
        self.temperatures_: np.ndarray | None = None

    @staticmethod
    def _to_logits(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        return np.log(np.clip(probs, eps, 1.0 - eps))

    @staticmethod
    def valid_mask(y_true: np.ndarray) -> np.ndarray:
        return (~np.isnan(y_true).any(axis=-1)) & (np.sum(y_true, axis=-1) > 0.5)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "TrajectoryCalibrator":
        logits = self._to_logits(probs)
        mask = self.valid_mask(y_true)
        n_horizons = probs.shape[1]

        if self.mode == "scalar":
            valid_logits = logits[mask]
            valid_y = y_true[mask]

            def loss_fn(t: float) -> float:
                p = np.clip(softmax(valid_logits / t, axis=-1), 1e-12, 1.0 - 1e-12)
                return float(-np.mean(np.sum(valid_y * np.log(p), axis=-1)))

            res = minimize_scalar(loss_fn, bounds=self.temp_bounds, method="bounded")
            self.temperatures_ = np.full(n_horizons, float(res.x), dtype=np.float64)

        elif self.mode == "horizon":
            temps = []
            for h in range(n_horizons):
                h_mask = mask[:, h]
                h_logits = logits[h_mask, h, :]
                h_y = y_true[h_mask, h, :]

                def loss_fn(t: float) -> float:
                    p = np.clip(softmax(h_logits / t, axis=-1), 1e-12, 1.0 - 1e-12)
                    return float(-np.mean(np.sum(h_y * np.log(p), axis=-1)))

                res = minimize_scalar(loss_fn, bounds=self.temp_bounds, method="bounded")
                temps.append(float(res.x))

            self.temperatures_ = np.asarray(temps, dtype=np.float64)

        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if self.temperatures_ is None:
            raise RuntimeError("TrajectoryCalibrator must be fitted before transform().")
        logits = self._to_logits(probs)
        return softmax(logits / self.temperatures_[None, :, None], axis=-1)


# =====================================================================
# 2. Calibration & Epistemic Disagreement Metrics
# =====================================================================

class CalibrationAndUncertaintyAnalyzer:
    """
    Computes probability calibration metrics (ECE, Brier score, NLL) and
    evaluates the relationship between ensemble disagreement and prediction error.
    """

    @staticmethod
    def _valid_mask(y_true: np.ndarray) -> np.ndarray:
        return (~np.isnan(y_true).any(axis=-1)) & (np.sum(y_true, axis=-1) > 0.5)

    @classmethod
    def compute_ece(
        cls,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> tuple[float, dict]:
        """
        Top-label Expected Calibration Error (ECE) on valid (N, ...) entries.
        Returns scalar ECE and bin statistics for reliability plotting.
        """
        if y_true.ndim == 3:
            mask = cls._valid_mask(y_true)
            yt = y_true[mask]
            yp = y_prob[mask]
        else:
            yt = y_true
            yp = y_prob

        confidences = np.max(yp, axis=-1)
        predictions = np.argmax(yp, axis=-1)
        targets = np.argmax(yt, axis=-1)
        accuracies = (predictions == targets).astype(np.float64)

        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_acc = np.full(n_bins, np.nan)
        bin_conf = np.full(n_bins, np.nan)
        bin_counts = np.zeros(n_bins, dtype=int)

        ece = 0.0
        n_total = len(confidences)

        for b in range(n_bins):
            if b == 0:
                in_bin = (confidences >= bin_edges[b]) & (confidences <= bin_edges[b + 1])
            else:
                in_bin = (confidences > bin_edges[b]) & (confidences <= bin_edges[b + 1])

            count = int(np.sum(in_bin))
            bin_counts[b] = count
            if count > 0 and n_total > 0:
                acc_b = float(np.mean(accuracies[in_bin]))
                conf_b = float(np.mean(confidences[in_bin]))
                bin_acc[b] = acc_b
                bin_conf[b] = conf_b
                ece += (count / n_total) * abs(acc_b - conf_b)

        return float(ece), {
            "bin_edges": bin_edges.tolist(),
            "bin_accuracy": bin_acc.tolist(),
            "bin_confidence": bin_conf.tolist(),
            "bin_counts": bin_counts.tolist(),
            "n_observations": n_total,
        }

    @classmethod
    def compute_brier_and_nll(
        cls,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        eps: float = 1e-12,
    ) -> dict[str, float]:
        mask = cls._valid_mask(y_true)
        yt = y_true[mask]
        yp = np.clip(y_prob[mask], eps, 1.0 - eps)

        brier = float(np.mean(np.sum((yp - yt) ** 2, axis=-1)))
        nll = float(-np.mean(np.sum(yt * np.log(yp), axis=-1)))
        return {"brier_score": brier, "nll": nll}

    @classmethod
    def compute_ensemble_disagreement(
        cls,
        y_prob_members: np.ndarray,
        eps: float = 1e-12,
    ) -> dict[str, np.ndarray]:
        """
        Decomposes predictive uncertainty across M ensemble members:
          y_prob_members: shape (M, N, H, C)
        Returns per-observation arrays of shape (N, H):
          - mean_sd: mean standard deviation across classes
          - mutual_information: H(E[p]) - E[H(p)] (epistemic uncertainty)
          - predictive_entropy: H(E[p]) (total uncertainty)
        """
        p_clip = np.clip(y_prob_members, eps, 1.0 - eps)
        p_mean = np.mean(p_clip, axis=0)  # (N, H, C)

        mean_sd = np.mean(np.std(p_clip, axis=0), axis=-1)
        total_entropy = -np.sum(p_mean * np.log(p_mean), axis=-1)
        expected_entropy = np.mean(-np.sum(p_clip * np.log(p_clip), axis=-1), axis=0)
        mutual_info = np.maximum(total_entropy - expected_entropy, 0.0)

        return {
            "mean_sd": mean_sd,
            "mutual_information": mutual_info,
            "predictive_entropy": total_entropy,
        }

    @classmethod
    def evaluate_disagreement_error_link(
        cls,
        y_true: np.ndarray,
        y_prob_members: np.ndarray,
        horizons: tuple[str, ...] = ("T0", "T6", "T12", "T24"),
        eps: float = 1e-12,
    ) -> dict:
        """
        Quantifies the association between ensemble disagreement and
        prediction error (Brier error, NLL, and misclassification).
        """
        mask = cls._valid_mask(y_true)
        p_mean = np.clip(np.mean(y_prob_members, axis=0), eps, 1.0 - eps)
        disagreement = cls.compute_ensemble_disagreement(y_prob_members, eps=eps)

        brier_err = np.sum((p_mean - y_true) ** 2, axis=-1)
        nll_err = -np.sum(y_true * np.log(p_mean), axis=-1)
        is_error = (np.argmax(p_mean, axis=-1) != np.argmax(y_true, axis=-1)).astype(int)

        def _summarize_subset(sub_mask: np.ndarray) -> dict:
            sd_vals = disagreement["mean_sd"][sub_mask]
            mi_vals = disagreement["mutual_information"][sub_mask]
            b_vals = brier_err[sub_mask]
            nll_vals = nll_err[sub_mask]
            err_flags = is_error[sub_mask]

            sp_sd_brier = spearmanr(sd_vals, b_vals)
            sp_sd_nll = spearmanr(sd_vals, nll_vals)
            sp_mi_brier = spearmanr(mi_vals, b_vals)
            pr_sd_brier = pearsonr(sd_vals, b_vals)

            correct_sd = sd_vals[err_flags == 0]
            wrong_sd = sd_vals[err_flags == 1]

            if len(correct_sd) > 0 and len(wrong_sd) > 0:
                mwu = mannwhitneyu(wrong_sd, correct_sd, alternative="greater")
                err_auroc_sd = float(roc_auc_score(err_flags, sd_vals))
                err_auroc_mi = float(roc_auc_score(err_flags, mi_vals))
                mwu_p = float(mwu.pvalue)
            else:
                err_auroc_sd = float("nan")
                err_auroc_mi = float("nan")
                mwu_p = float("nan")

            # Selective prediction (risk-coverage curve at 100%, 80%, 60%, 40%)
            order = np.argsort(sd_vals)  # lowest disagreement first
            risk_coverage = {}
            for cov in (1.0, 0.8, 0.6, 0.4):
                k = max(1, int(np.floor(cov * len(order))))
                idx = order[:k]
                risk_coverage[f"coverage_{int(cov * 100)}pct"] = {
                    "brier_score": float(np.mean(b_vals[idx])),
                    "error_rate": float(np.mean(err_flags[idx])),
                    "n_observations": int(k),
                }

            return {
                "n_observations": int(np.sum(sub_mask)),
                "spearman_sd_vs_brier": float(sp_sd_brier.statistic),
                "spearman_sd_vs_brier_pvalue": float(sp_sd_brier.pvalue),
                "spearman_sd_vs_nll": float(sp_sd_nll.statistic),
                "spearman_sd_vs_nll_pvalue": float(sp_sd_nll.pvalue),
                "spearman_mi_vs_brier": float(sp_mi_brier.statistic),
                "pearson_sd_vs_brier": float(pr_sd_brier.statistic),
                "mean_sd_correct": float(np.mean(correct_sd)) if len(correct_sd) else float("nan"),
                "mean_sd_incorrect": float(np.mean(wrong_sd)) if len(wrong_sd) else float("nan"),
                "mann_whitney_p_incorrect_gt_correct": mwu_p,
                "error_detection_auroc_sd": err_auroc_sd,
                "error_detection_auroc_mi": err_auroc_mi,
                "selective_prediction_risk_coverage": risk_coverage,
            }

        results = {"overall": _summarize_subset(mask), "by_horizon": {}}
        for h_idx, h_name in enumerate(horizons[: y_true.shape[1]]):
            h_mask = np.zeros_like(mask)
            h_mask[:, h_idx] = mask[:, h_idx]
            results["by_horizon"][h_name] = _summarize_subset(h_mask)

        return results

