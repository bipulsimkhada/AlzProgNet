import numpy as np
import pandas as pd

CLASS_NAMES = ["CN", "MCI", "AD"]
TIME_NAMES = ["current", "6_month", "12_month", "24_month"]


def evaluate_model(
    y_true,
    y_pred,
    metadata=None,
    class_names=None,
    time_names=None,
):
    """
    Refined longitudinal classification & trajectory evaluation.

    Parameters
    ----------
    y_true : array-like, shape (N, T, C)
        One-hot encoded true labels.
    y_pred : array-like, shape (N, T, C)
        Predicted class probabilities.
    metadata : pd.DataFrame, optional
        Metadata from create_dataset() containing missingness and inferred label columns.
    """
    class_names = CLASS_NAMES if class_names is None else list(class_names)
    time_names = TIME_NAMES if time_names is None else list(time_names)

    if hasattr(y_true, "numpy"):
        y_true = y_true.numpy()
    if hasattr(y_pred, "numpy"):
        y_pred = y_pred.numpy()

    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)

    if y_true.ndim != 3 or y_pred.ndim != 3 or y_true.shape != y_pred.shape:
        raise ValueError(f"Expected matching 3D shapes (N, T, C), got {y_true.shape} and {y_pred.shape}.")

    n_samples, n_times, n_classes = y_true.shape
    if n_classes != len(class_names) or n_times != len(time_names):
        raise ValueError("Mismatch between tensor dimensions and class_names/time_names.")

    if metadata is not None and len(metadata) != n_samples:
        raise ValueError(f"metadata length ({len(metadata)}) must match y_true samples ({n_samples}).")

    true_labels = np.argmax(y_true, axis=-1)  # (N, T)
    pred_labels = np.argmax(y_pred, axis=-1)  # (N, T)

    # =========================================================
    # Subject-Level Trajectory Masks
    # =========================================================
    step_true_delta = np.diff(true_labels, axis=1)  # (N, T-1): t -> t+1
    step_pred_delta = np.diff(pred_labels, axis=1)

    # Cumulative delta from baseline (t=0 -> t=h for h in 1..T-1)
    cum_true_delta = true_labels[:, 1:] - true_labels[:, :1]
    cum_pred_delta = pred_labels[:, 1:] - pred_labels[:, :1]

    stable_mask = np.all(true_labels == true_labels[:, :1], axis=1)
    converter_mask = ~stable_mask
    has_forward = np.any(step_true_delta > 0, axis=1)
    has_reverse = np.any(step_true_delta < 0, axis=1)

    cohort_masks = {
        "all": np.ones(n_samples, dtype=bool),
        "stable": stable_mask,
        "converter": converter_mask,
        "forward_converter": converter_mask & has_forward & ~has_reverse,
        "reverse_converter": converter_mask & has_reverse & ~has_forward,
        "mixed_converter": converter_mask & has_forward & has_reverse,
    }

    # =========================================================
    # Helpers
    # =========================================================
    def safe_div(a, b):
        return float(a / b) if b > 0 else np.nan

    def binary_detection_stats(y_true_bin, y_pred_bin):
        """Sensitivity (TPR), Specificity (TNR), FPR, Precision, F1."""
        t = np.asarray(y_true_bin, dtype=bool).ravel()
        p = np.asarray(y_pred_bin, dtype=bool).ravel()
        if t.size == 0:
            return {"support_pos": 0, "support_neg": 0, "sensitivity": np.nan, "specificity": np.nan, "fpr": np.nan, "precision": np.nan, "f1": np.nan}

        tp = int(np.sum(t & p))
        fn = int(np.sum(t & ~p))
        fp = int(np.sum(~t & p))
        tn = int(np.sum(~t & ~p))

        sens = safe_div(tp, tp + fn)
        spec = safe_div(tn, tn + fp)
        fpr = safe_div(fp, fp + tn)
        prec = safe_div(tp, tp + fp)
        f1 = safe_div(2 * tp, 2 * tp + fp + fn)

        return {
            "support_pos": tp + fn,
            "support_neg": tn + fp,
            "sensitivity": sens,
            "specificity": spec,
            "fpr": fpr,
            "precision": prec,
            "f1": f1,
        }

    def classification_metrics(true_arr, pred_arr):
        t = np.asarray(true_arr).ravel()
        p = np.asarray(pred_arr).ravel()
        if t.size == 0:
            return {
                "count": 0,
                "accuracy": np.nan,
                "macro_precision": np.nan,
                "macro_recall": np.nan,
                "macro_f1": np.nan,
                "confusion_matrix": np.zeros((n_classes, n_classes), dtype=int).tolist(),
                "per_class": {c: {"precision": np.nan, "recall": np.nan, "f1": np.nan, "support": 0} for c in class_names},
            }

        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        np.add.at(cm, (t, p), 1)

        per_class = {}
        precisions, recalls, f1s = [], [], []

        for c, name in enumerate(class_names):
            tp = cm[c, c]
            support = int(cm[c, :].sum())
            pred_cnt = int(cm[:, c].sum())

            rec = safe_div(tp, support)
            prec = 0.0 if (pred_cnt == 0 and support > 0) else safe_div(tp, pred_cnt)
            f1 = np.nan if support == 0 else (0.0 if (prec + rec) == 0 else float(2 * prec * rec / (prec + rec)))

            per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
            if support > 0:
                precisions.append(prec)
                recalls.append(rec)
                f1s.append(f1)

        return {
            "count": int(t.size),
            "accuracy": safe_div(np.trace(cm), cm.sum()),
            "macro_precision": float(np.mean(precisions)) if precisions else np.nan,
            "macro_recall": float(np.mean(recalls)) if recalls else np.nan,
            "macro_f1": float(np.mean(f1s)) if f1s else np.nan,
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
        }

    # =========================================================
    # 2 & 3. Transition Metrics (Overall, By Horizon, By Sub-Category, Sensitivity/FPR)
    # =========================================================
    def compute_transition_block(t_delta, p_delta, t_from_state, t_to_state, horizon_labels):
        """
        Computes exact delta accuracy, direction accuracy, sub-category breakdowns,
        and transition sensitivity / FPR across given transition arrays of shape (M, H).
        """
        if t_delta.shape[0] == 0:
            return {"transition_count": 0}

        t_dir = np.sign(t_delta)
        p_dir = np.sign(p_delta)

        def _delta_summary(mask_2d):
            cnt = int(np.sum(mask_2d))
            if cnt == 0:
                return {"count": 0, "exact_delta_accuracy": np.nan, "direction_accuracy": np.nan}
            return {
                "count": cnt,
                "exact_delta_accuracy": float(np.mean(t_delta[mask_2d] == p_delta[mask_2d])),
                "direction_accuracy": float(np.mean(t_dir[mask_2d] == p_dir[mask_2d])),
            }

        # Overall & by true direction sub-categories
        overall = _delta_summary(np.ones_like(t_delta, dtype=bool))
        by_direction_category = {
            "stable (delta=0)": _delta_summary(t_delta == 0),
            "any_change (delta!=0)": _delta_summary(t_delta != 0),
            "forward (delta>0)": _delta_summary(t_delta > 0),
            "reverse (delta<0)": _delta_summary(t_delta < 0),
        }

        # By specific state pair (e.g., CN->MCI, MCI->AD, MCI->CN)
        by_state_pair = {}
        for c_from, name_from in enumerate(class_names):
            for c_to, name_to in enumerate(class_names):
                pair_mask = (t_from_state == c_from) & (t_to_state == c_to)
                if np.any(pair_mask):
                    by_state_pair[f"{name_from}->{name_to}"] = _delta_summary(pair_mask)

        # Sensitivity & False Positive Rate for detecting transitions
        detection_rates = {
            "any_transition": binary_detection_stats(t_delta != 0, p_delta != 0),
            "forward_progression": binary_detection_stats(t_delta > 0, p_delta > 0),
            "reverse_reversion": binary_detection_stats(t_delta < 0, p_delta < 0),
        }

        # Per-horizon breakdown
        by_horizon = {}
        for h_idx, h_name in enumerate(horizon_labels):
            td_h = t_delta[:, h_idx]
            pd_h = p_delta[:, h_idx]
            tdir_h = t_dir[:, h_idx]
            pdir_h = p_dir[:, h_idx]

            def _h_sub(m1d):
                c = int(np.sum(m1d))
                if c == 0:
                    return {"count": 0, "exact_delta_accuracy": np.nan, "direction_accuracy": np.nan}
                return {
                    "count": c,
                    "exact_delta_accuracy": float(np.mean(td_h[m1d] == pd_h[m1d])),
                    "direction_accuracy": float(np.mean(tdir_h[m1d] == pdir_h[m1d])),
                }

            by_horizon[h_name] = {
                "overall": _h_sub(np.ones_like(td_h, dtype=bool)),
                "by_direction_category": {
                    "stable (delta=0)": _h_sub(td_h == 0),
                    "any_change (delta!=0)": _h_sub(td_h != 0),
                    "forward (delta>0)": _h_sub(td_h > 0),
                    "reverse (delta<0)": _h_sub(td_h < 0),
                },
                "detection_rates": {
                    "any_transition": binary_detection_stats(td_h != 0, pd_h != 0),
                    "forward_progression": binary_detection_stats(td_h > 0, pd_h > 0),
                    "reverse_reversion": binary_detection_stats(td_h < 0, pd_h < 0),
                },
            }

        return {
            "overall": overall,
            "by_direction_category": by_direction_category,
            "by_state_pair": by_state_pair,
            "detection_rates": detection_rates,
            "by_horizon": by_horizon,
        }

    def transition_metrics(mask):
        step_names = [f"{time_names[i]}->{time_names[i+1]}" for i in range(n_times - 1)]
        cum_names = [f"{time_names[0]}->{time_names[i]}" for i in range(1, n_times)]

        return {
            "step_to_step": compute_transition_block(
                step_true_delta[mask],
                step_pred_delta[mask],
                true_labels[mask, :-1],
                true_labels[mask, 1:],
                step_names,
            ),
            "from_baseline": compute_transition_block(
                cum_true_delta[mask],
                cum_pred_delta[mask],
                np.repeat(true_labels[mask, :1], n_times - 1, axis=1),
                true_labels[mask, 1:],
                cum_names,
            ),
        }

    # =========================================================
    # 3. Baseline vs. Future-Horizon Incremental Prognostic Value
    # =========================================================
    def prognostic_value_metrics(mask):
        t_sub = true_labels[mask]
        p_sub = pred_labels[mask]
        if t_sub.shape[0] == 0:
            return {}

        baseline_true = t_sub[:, 0]
        baseline_pred = p_sub[:, 0]

        # Future horizons pooled (t = 1..T-1)
        future_true = t_sub[:, 1:]
        future_pred = p_sub[:, 1:]
        baseline_repeated = np.repeat(baseline_true[:, None], n_times - 1, axis=1)

        # Subset of future timepoints where diagnosis actually changed from baseline
        changed_from_bl = future_true != baseline_repeated
        unchanged_from_bl = ~changed_from_bl

        by_future_horizon = {}
        for h in range(1, n_times):
            h_name = time_names[h]
            changed_h = t_sub[:, h] != baseline_true

            model_acc = safe_div(np.sum(p_sub[:, h] == t_sub[:, h]), len(t_sub))
            persistence_acc = safe_div(np.sum(baseline_true == t_sub[:, h]), len(t_sub))

            # Incremental value on future converters (where copying baseline fails 100% of the time)
            conv_model_acc = safe_div(np.sum(p_sub[changed_h, h] == t_sub[changed_h, h]), np.sum(changed_h))

            # Conditioned on getting baseline right
            bl_correct = baseline_pred == baseline_true
            cond_acc = safe_div(np.sum(p_sub[bl_correct, h] == t_sub[bl_correct, h]), np.sum(bl_correct))

            by_future_horizon[h_name] = {
                "model_accuracy": model_acc,
                "baseline_persistence_accuracy": persistence_acc,
                "accuracy_gain_over_persistence": model_acc - persistence_acc if not np.isnan(model_acc) else np.nan,
                "future_changed_from_baseline_count": int(np.sum(changed_h)),
                "future_changed_from_baseline_accuracy": conv_model_acc,
                "accuracy_given_correct_baseline": cond_acc,
            }

        pooled_model_acc = safe_div(np.sum(future_pred == future_true), future_true.size)
        pooled_persist_acc = safe_div(np.sum(baseline_repeated == future_true), future_true.size)

        return {
            "baseline_only": classification_metrics(baseline_true, baseline_pred),
            "future_horizons_pooled": classification_metrics(future_true, future_pred),
            "incremental_prognosis": {
                "pooled_future_model_accuracy": pooled_model_acc,
                "pooled_baseline_persistence_accuracy": pooled_persist_acc,
                "pooled_gain_over_persistence": pooled_model_acc - pooled_persist_acc if not np.isnan(pooled_model_acc) else np.nan,
                "future_changed_from_baseline_accuracy": safe_div(
                    np.sum(future_pred[changed_from_bl] == future_true[changed_from_bl]),
                    np.sum(changed_from_bl),
                ),
                "future_unchanged_from_baseline_accuracy": safe_div(
                    np.sum(future_pred[unchanged_from_bl] == future_true[unchanged_from_bl]),
                    np.sum(unchanged_from_bl),
                ),
                "by_future_horizon": by_future_horizon,
            },
        }

    # =========================================================
    # Core Cohort Evaluator
    # =========================================================
    def evaluate_cohort(mask):
        mask = np.asarray(mask, dtype=bool)
        t_sub = true_labels[mask]
        p_sub = pred_labels[mask]

        by_time = {
            t_name: classification_metrics(t_sub[:, t], p_sub[:, t])
            for t, t_name in enumerate(time_names)
        }

        exact_seq = float(np.mean(np.all(t_sub == p_sub, axis=1))) if t_sub.shape[0] > 0 else np.nan

        return {
            "subject_count": int(np.sum(mask)),
            "overall": classification_metrics(t_sub, p_sub),
            "exact_sequence_accuracy": exact_seq,
            "by_time": by_time,
            "prognostic_value": prognostic_value_metrics(mask),
            "transitions": transition_metrics(mask),
        }

    # =========================================================
    # 3. Metadata Analysis: Inferred Labels & Missingness Patterns
    # =========================================================
    def evaluate_metadata_slices(meta_df):
        meta_results = {}

        # A. Inferred vs. Observed Label Analysis
        inferred_cols = ["is_inferred_DX", "is_inferred_DX6", "is_inferred_DX12", "is_inferred_DX24"]
        if all(c in meta_df.columns for c in inferred_cols):
            inf_matrix = meta_df[inferred_cols].to_numpy(dtype=bool)  # (N, 4)
            obs_matrix = ~inf_matrix

            # Cell-level (timepoint-level) observed vs inferred classification
            meta_results["inferred_labels"] = {
                "cell_level": {
                    "observed_labels": classification_metrics(true_labels[obs_matrix], pred_labels[obs_matrix]),
                    "inferred_labels": classification_metrics(true_labels[inf_matrix], pred_labels[inf_matrix]),
                },
                "by_horizon": {
                    time_names[t]: {
                        "observed": classification_metrics(true_labels[obs_matrix[:, t], t], pred_labels[obs_matrix[:, t], t]),
                        "inferred": classification_metrics(true_labels[inf_matrix[:, t], t], pred_labels[inf_matrix[:, t], t]),
                    }
                    for t in range(n_times)
                },
                "trajectory_level": {
                    "strictly_observed_trajectories": evaluate_cohort(np.all(obs_matrix, axis=1)),
                    "trajectories_with_any_inferred": evaluate_cohort(np.any(inf_matrix, axis=1)),
                },
            }

        # B. Missingness Patterns Analysis
        if "n_missing_features" in meta_df.columns:
            n_miss = meta_df["n_missing_features"].to_numpy()
            bins = {
                "complete_features (0 missing)": n_miss == 0,
                "low_missing (1-3 missing)": (n_miss >= 1) & (n_miss <= 3),
                "moderate_missing (4-8 missing)": (n_miss >= 4) & (n_miss <= 8),
                "high_missing (>8 missing)": n_miss > 8,
            }
            by_missing_count = {
                label: evaluate_cohort(b_mask)
                for label, b_mask in bins.items()
                if np.any(b_mask)
            }

            # Top exact missingness patterns (e.g., "FDG,AV45,ABETA,PTAU,TAU")
            by_exact_pattern = {}
            if "missing_feature_list" in meta_df.columns:
                patterns = meta_df["missing_feature_list"].fillna("").replace("", "COMPLETE")
                for pat, cnt in patterns.value_counts().head(10).items():
                    pat_mask = (patterns == pat).to_numpy()
                    by_exact_pattern[pat] = {
                        "subject_count": int(cnt),
                        "overall_accuracy": classification_metrics(true_labels[pat_mask], pred_labels[pat_mask])["accuracy"],
                        "future_accuracy": classification_metrics(true_labels[pat_mask, 1:], pred_labels[pat_mask, 1:])["accuracy"],
                        "step_transition_direction_accuracy": transition_metrics(pat_mask)["step_to_step"]["overall"]["direction_accuracy"],
                    }

            # Per-feature missing vs present accuracy impact
            by_feature_missingness = {}
            miss_flag_cols = [c for c in meta_df.columns if c.startswith("is_missing_")]
            for col in miss_flag_cols:
                feat_name = col.replace("is_missing_", "")
                is_miss = meta_df[col].to_numpy(dtype=bool)
                if np.any(is_miss) and np.any(~is_miss):
                    by_feature_missingness[feat_name] = {
                        "missing_count": int(np.sum(is_miss)),
                        "present_future_accuracy": classification_metrics(true_labels[~is_miss, 1:], pred_labels[~is_miss, 1:])["accuracy"],
                        "missing_future_accuracy": classification_metrics(true_labels[is_miss, 1:], pred_labels[is_miss, 1:])["accuracy"],
                        "present_transition_dir_acc": transition_metrics(~is_miss)["step_to_step"]["overall"]["direction_accuracy"],
                        "missing_transition_dir_acc": transition_metrics(is_miss)["step_to_step"]["overall"]["direction_accuracy"],
                    }

            meta_results["missingness_analysis"] = {
                "by_missing_count_bins": by_missing_count,
                "top_missingness_patterns": by_exact_pattern,
                "by_feature_missingness": by_feature_missingness,
            }

        return meta_results

    # =========================================================
    # Final Output Assembly
    # =========================================================
    results = {
        "sample_count": int(n_samples),
        "class_names": class_names,
        "time_names": time_names,
        "cohorts": {
            name: evaluate_cohort(mask)
            for name, mask in cohort_masks.items()
        },
    }

    if metadata is not None:
        results["metadata_analysis"] = evaluate_metadata_slices(metadata)

    return results