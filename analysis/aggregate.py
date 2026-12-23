import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COHORTS = [
    "all",
    "stable",
    "converter",
    "forward_converter",
    "reverse_converter",
    "mixed_converter",
]

COHORT_LABELS = {
    "all": "All",
    "stable": "Stable",
    "converter": "Converter",
    "forward_converter": "Forward Converter",
    "reverse_converter": "Reverse Converter",
    "mixed_converter": "Mixed Converter",
}

MISSING_BINS = [
    "complete_features (0 missing)",
    "low_missing (1-3 missing)",
    "moderate_missing (4-8 missing)",
    "high_missing (>8 missing)",
]

TIME_NAMES = ["current", "6_month", "12_month", "24_month"]
FUTURE_TIMES = ["6_month", "12_month", "24_month"]
CLASS_NAMES = ["CN", "MCI", "AD"]
STATE_PAIRS = ["CN->CN", "CN->MCI", "MCI->MCI", "MCI->AD", "MCI->CN"]


# =========================================================
# Helpers
# =========================================================

def _get_nested(d: dict, keys: list[str], default=np.nan):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return default if cur is None else cur


def _summarize(values: list, decimals: int = 3) -> dict:
    arr = np.asarray(values, dtype=float)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return {"mean": np.nan, "sd": np.nan, "n_valid": 0, "mean_sd": "N/A"}

    mean = float(np.mean(valid))
    sd = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
    return {
        "mean": mean,
        "sd": sd,
        "n_valid": int(valid.size),
        "mean_sd": f"{mean:.{decimals}f} ± {sd:.{decimals}f}",
    }


def _summarize_tree(node, decimals: int = 3):
    if isinstance(node, list):
        return _summarize(node, decimals=decimals)
    if isinstance(node, dict):
        return {k: _summarize_tree(v, decimals=decimals) for k, v in node.items()}
    return node


def _init_cohort_dict() -> dict:
    """Initializes the full metric container for any cohort-shaped block."""
    return {
        "subject_count": [],
        "exact_sequence_accuracy": [],
        "overall": {
            m: [] for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
        },
        "overall_per_class": {
            c: {m: [] for m in ["precision", "recall", "f1", "support"]}
            for c in CLASS_NAMES
        },
        "by_time": {
            t: {
                "metrics": {
                    m: [] for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
                },
                "per_class": {
                    c: {m: [] for m in ["precision", "recall", "f1"]}
                    for c in CLASS_NAMES
                },
            }
            for t in TIME_NAMES
        },
        "prognostic_value": {
            "future_pooled_macro_f1": [],
            "future_pooled_accuracy": [],
            "pooled_gain_over_persistence": [],
            "future_changed_from_baseline_accuracy": [],
            "by_future_horizon": {
                h: {
                    "model_accuracy": [],
                    "baseline_persistence_accuracy": [],
                    "accuracy_gain_over_persistence": [],
                    "future_changed_from_baseline_accuracy": [],
                }
                for h in FUTURE_TIMES
            },
        },
        "transitions": {
            "step_exact_delta_acc": [],
            "step_direction_acc": [],
            "any_transition_sensitivity": [],
            "any_transition_specificity": [],
            "any_transition_fpr": [],
            "any_transition_f1": [],
            "forward_progression_f1": [],
            "forward_direction_acc": [],
            "any_change_direction_acc": [],
            "step_by_state_pair_exact_acc": {pair: [] for pair in STATE_PAIRS},
            "from_bl_by_state_pair_exact_acc": {pair: [] for pair in STATE_PAIRS},
        },
    }


def _append_cohort_data(target: dict, cdata: dict | None):
    """Appends one fold's cohort-shaped metrics (pads with NaN if a bin is absent)."""
    cdata = cdata or {}

    target["subject_count"].append(cdata.get("subject_count", np.nan))
    target["exact_sequence_accuracy"].append(cdata.get("exact_sequence_accuracy", np.nan))

    # Overall & per-class
    overall = cdata.get("overall", {})
    for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
        target["overall"][m].append(overall.get(m, np.nan))

    for c in CLASS_NAMES:
        pc = _get_nested(overall, ["per_class", c], {})
        for m in ["precision", "recall", "f1", "support"]:
            target["overall_per_class"][c][m].append(pc.get(m, np.nan))

    # By timepoint
    for t in TIME_NAMES:
        tdata = _get_nested(cdata, ["by_time", t], {})
        for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
            target["by_time"][t]["metrics"][m].append(tdata.get(m, np.nan))
        for c in CLASS_NAMES:
            pc = _get_nested(tdata, ["per_class", c], {})
            for m in ["precision", "recall", "f1"]:
                target["by_time"][t]["per_class"][c][m].append(pc.get(m, np.nan))

    # Prognostic value
    pv = cdata.get("prognostic_value", {})
    target["prognostic_value"]["future_pooled_macro_f1"].append(
        _get_nested(pv, ["future_horizons_pooled", "macro_f1"])
    )
    target["prognostic_value"]["future_pooled_accuracy"].append(
        _get_nested(pv, ["future_horizons_pooled", "accuracy"])
    )
    inc = pv.get("incremental_prognosis", {})
    target["prognostic_value"]["pooled_gain_over_persistence"].append(
        inc.get("pooled_gain_over_persistence", np.nan)
    )
    target["prognostic_value"]["future_changed_from_baseline_accuracy"].append(
        inc.get("future_changed_from_baseline_accuracy", np.nan)
    )
    for h in FUTURE_TIMES:
        h_inc = _get_nested(inc, ["by_future_horizon", h], {})
        for k in [
            "model_accuracy",
            "baseline_persistence_accuracy",
            "accuracy_gain_over_persistence",
            "future_changed_from_baseline_accuracy",
        ]:
            target["prognostic_value"]["by_future_horizon"][h][k].append(
                h_inc.get(k, np.nan)
            )

    # Transitions
    step = _get_nested(cdata, ["transitions", "step_to_step"], {})
    target["transitions"]["step_exact_delta_acc"].append(
        _get_nested(step, ["overall", "exact_delta_accuracy"])
    )
    target["transitions"]["step_direction_acc"].append(
        _get_nested(step, ["overall", "direction_accuracy"])
    )
    any_det = _get_nested(step, ["detection_rates", "any_transition"], {})
    target["transitions"]["any_transition_sensitivity"].append(
        any_det.get("sensitivity", np.nan)
    )
    target["transitions"]["any_transition_specificity"].append(
        any_det.get("specificity", np.nan)
    )
    target["transitions"]["any_transition_fpr"].append(
        any_det.get("fpr", np.nan)
    )
    target["transitions"]["any_transition_f1"].append(
        any_det.get("f1", np.nan)
    )
    target["transitions"]["forward_progression_f1"].append(
        _get_nested(step, ["detection_rates", "forward_progression", "f1"])
    )
    target["transitions"]["forward_direction_acc"].append(
        _get_nested(
            cdata,
            [
                "transitions",
                "from_baseline",
                "by_direction_category",
                "forward (delta>0)",
                "direction_accuracy",
            ],
        )
    )

    target["transitions"]["any_change_direction_acc"].append(
            _get_nested(
                cdata,
                [
                    "transitions",
                    "from_baseline",
                    "by_direction_category",
                    "any_change (delta!=0)",
                    "direction_accuracy",
                ],
            )
        )

    step_pairs = _get_nested(step, ["by_state_pair"], {})
    for pair in STATE_PAIRS:
        target["transitions"]["step_by_state_pair_exact_acc"][pair].append(
            _get_nested(step_pairs, [pair, "exact_delta_accuracy"])
        )

    from_bl_pairs = _get_nested(cdata, ["transitions", "from_baseline", "by_state_pair"], {})
    for pair in STATE_PAIRS:
        target["transitions"]["from_bl_by_state_pair_exact_acc"][pair].append(
            _get_nested(from_bl_pairs, [pair, "exact_delta_accuracy"])
        )


def _init_classification_dict() -> dict:
    return {m: [] for m in ["count", "accuracy", "macro_precision", "macro_recall", "macro_f1"]}


def _append_classification_data(target: dict, cls_data: dict | None):
    cls_data = cls_data or {}
    for m in ["count", "accuracy", "macro_precision", "macro_recall", "macro_f1"]:
        target[m].append(cls_data.get(m, np.nan))


# =========================================================
# 1. Load & Aggregate 10-Fold CV Results for One Model
# =========================================================

def get_detail_result(path: str | Path) -> dict:
    result_dir = Path(path)
    json_files = sorted(result_dir.glob("result_*.json"))
    if not json_files:
        raise FileNotFoundError(f"No result_*.json files found in {result_dir}")

    # Preserve all existing top-level cohort keys
    results = {cohort: _init_cohort_dict() for cohort in COHORTS}

    # Add metadata_analysis slices (inferred + missingness)
    results["inferred_labels"] = {
        "cell_level": {
            "observed_labels": _init_classification_dict(),
            "inferred_labels": _init_classification_dict(),
        },
        "by_horizon": {
            t: {
                "observed": _init_classification_dict(),
                "inferred": _init_classification_dict(),
            }
            for t in TIME_NAMES
        },
        "trajectory_level": {
            "strictly_observed_trajectories": _init_cohort_dict(),
            "trajectories_with_any_inferred": _init_cohort_dict(),
        },
    }

    results["missingness_analysis"] = {
        "by_missing_count_bins": {b: _init_cohort_dict() for b in MISSING_BINS}
    }

    for json_file in json_files:
        with open(json_file, "r") as f:
            data = json.load(f)

        # 1. Regular Cohorts
        cohorts_root = data["cohorts"]
        for cohort in COHORTS:
            _append_cohort_data(results[cohort], cohorts_root.get(cohort))

        # 2. Inferred Labels
        meta = data.get("metadata_analysis", {})
        inf_root = meta.get("inferred_labels", {})

        for key in ["observed_labels", "inferred_labels"]:
            _append_classification_data(
                results["inferred_labels"]["cell_level"][key],
                _get_nested(inf_root, ["cell_level", key], {}),
            )

        for t in TIME_NAMES:
            for key in ["observed", "inferred"]:
                _append_classification_data(
                    results["inferred_labels"]["by_horizon"][t][key],
                    _get_nested(inf_root, ["by_horizon", t, key], {}),
                )

        for key in ["strictly_observed_trajectories", "trajectories_with_any_inferred"]:
            _append_cohort_data(
                results["inferred_labels"]["trajectory_level"][key],
                _get_nested(inf_root, ["trajectory_level", key], None),
            )

        # 3. Missingness Bins
        miss_bins = _get_nested(meta, ["missingness_analysis", "by_missing_count_bins"], {})
        for b in MISSING_BINS:
            _append_cohort_data(
                results["missingness_analysis"]["by_missing_count_bins"][b],
                miss_bins.get(b),
            )

    return results


def calculate_mean_sd(results: dict, decimals: int = 3) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return _summarize_tree(results, decimals=decimals)