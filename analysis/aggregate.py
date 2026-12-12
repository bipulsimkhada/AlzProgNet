import json
import warnings
from pathlib import Path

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


# =========================================================
# 1. Load & Aggregate 10-Fold CV Results for One Model
# =========================================================

def get_detail_result(path: str | Path) -> dict:
    result_dir = Path(path)
    json_files = sorted(result_dir.glob("result_*.json"))
    if not json_files:
        raise FileNotFoundError(f"No result_*.json files found in {result_dir}")

    results = {}
    for cohort in COHORTS:
        results[cohort] = {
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
                "step_by_state_pair_exact_acc": {pair: [] for pair in STATE_PAIRS},
                "from_bl_by_state_pair_exact_acc": {pair: [] for pair in STATE_PAIRS},
            },
        }

    for json_file in json_files:
        with open(json_file, "r") as f:
            data = json.load(f)

        cohorts_root = data["cohorts"]

        for cohort in COHORTS:
            cdata = cohorts_root[cohort]

            results[cohort]["subject_count"].append(cdata["subject_count"])
            results[cohort]["exact_sequence_accuracy"].append(cdata["exact_sequence_accuracy"])

            # Overall & per-class
            overall = cdata["overall"]
            for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
                results[cohort]["overall"][m].append(overall[m])

            for c in CLASS_NAMES:
                pc = overall["per_class"][c]
                for m in ["precision", "recall", "f1", "support"]:
                    results[cohort]["overall_per_class"][c][m].append(pc[m])

            # By timepoint
            for t in TIME_NAMES:
                tdata = cdata["by_time"][t]
                for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
                    results[cohort]["by_time"][t]["metrics"][m].append(tdata[m])
                for c in CLASS_NAMES:
                    pc = tdata["per_class"][c]
                    for m in ["precision", "recall", "f1"]:
                        results[cohort]["by_time"][t]["per_class"][c][m].append(pc[m])

            # Prognostic value
            pv = cdata.get("prognostic_value", {})
            results[cohort]["prognostic_value"]["future_pooled_macro_f1"].append(
                _get_nested(pv, ["future_horizons_pooled", "macro_f1"])
            )
            results[cohort]["prognostic_value"]["future_pooled_accuracy"].append(
                _get_nested(pv, ["future_horizons_pooled", "accuracy"])
            )
            inc = pv.get("incremental_prognosis", {})
            results[cohort]["prognostic_value"]["pooled_gain_over_persistence"].append(
                inc.get("pooled_gain_over_persistence", np.nan)
            )
            results[cohort]["prognostic_value"]["future_changed_from_baseline_accuracy"].append(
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
                    results[cohort]["prognostic_value"]["by_future_horizon"][h][k].append(
                        h_inc.get(k, np.nan)
                    )

            # Transitions
            step = _get_nested(cdata, ["transitions", "step_to_step"], {})
            results[cohort]["transitions"]["step_exact_delta_acc"].append(
                _get_nested(step, ["overall", "exact_delta_accuracy"])
            )
            results[cohort]["transitions"]["step_direction_acc"].append(
                _get_nested(step, ["overall", "direction_accuracy"])
            )
            any_det = _get_nested(step, ["detection_rates", "any_transition"], {})
            results[cohort]["transitions"]["any_transition_sensitivity"].append(
                any_det.get("sensitivity", np.nan)
            )
            results[cohort]["transitions"]["any_transition_specificity"].append(
                any_det.get("specificity", np.nan)
            )
            results[cohort]["transitions"]["any_transition_fpr"].append(
                any_det.get("fpr", np.nan)
            )
            results[cohort]["transitions"]["any_transition_f1"].append(
                any_det.get("f1", np.nan)
            )
            results[cohort]["transitions"]["forward_progression_f1"].append(
                _get_nested(step, ["detection_rates", "forward_progression", "f1"])
            )

            results[cohort]["transitions"]["forward_direction_acc"].append(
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

            step_pairs = _get_nested(step, ["by_state_pair"], {})
            for pair in STATE_PAIRS:
                results[cohort]["transitions"]["step_by_state_pair_exact_acc"][pair].append(
                    _get_nested(step_pairs, [pair, "exact_delta_accuracy"])
                )

            from_bl_pairs = _get_nested(cdata, ["transitions", "from_baseline", "by_state_pair"], {})
            for pair in STATE_PAIRS:
                results[cohort]["transitions"]["from_bl_by_state_pair_exact_acc"][pair].append(
                    _get_nested(from_bl_pairs, [pair, "exact_delta_accuracy"])
                )

    return results


def calculate_mean_sd(results: dict, decimals: int = 3) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return _summarize_tree(results, decimals=decimals)


