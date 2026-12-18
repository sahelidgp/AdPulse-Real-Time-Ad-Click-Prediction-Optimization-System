import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import NUMERIC_FEATURES


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bin_edges: List[float] | None = None,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and incoming arrays."""
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]

    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    if bin_edges is None:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(exp_arr, quantiles)).tolist()
    else:
        edges = list(bin_edges)

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(exp_arr), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act_arr), 1), eps, None)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def build_reference_stats(
    X_train: pd.DataFrame,
    y_prob_val: np.ndarray,
    n_bins: int = 10,
) -> Dict:
    """Capture baseline feature quantiles, null rates, and prediction distribution for drift monitoring."""
    numeric_stats = {}
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)

    for col in NUMERIC_FEATURES:
        if col not in X_train.columns:
            continue
        series = X_train[col].dropna().to_numpy(dtype=np.float64)
        edges = np.unique(np.quantile(series, quantiles)).tolist() if len(series) > 0 else [0.0, 1.0]
        if len(edges) >= 2:
            edges[0] = -1e18
            edges[-1] = 1e18
            hist_counts, _ = np.histogram(series, bins=edges)
            pcts = (hist_counts / max(len(series), 1)).tolist()
        else:
            pcts = [1.0]
        numeric_stats[col] = {
            "bin_edges": edges,
            "bin_pcts": pcts,
            "null_rate": float(X_train[col].isnull().mean()),
            "mean": float(np.mean(series)) if len(series) > 0 else 0.0,
            "std": float(np.std(series)) if len(series) > 0 else 0.0,
        }

    prob_edges = np.unique(np.quantile(y_prob_val, quantiles)).tolist()
    if len(prob_edges) >= 2:
        prob_edges[0] = 0.0
        prob_edges[-1] = 1.0
        prob_counts, _ = np.histogram(y_prob_val, bins=prob_edges)
        prob_pcts = (prob_counts / max(len(y_prob_val), 1)).tolist()
    else:
        prob_pcts = [1.0]

    return {
        "numeric_features": numeric_stats,
        "prediction_ctr": {
            "bin_edges": prob_edges,
            "bin_pcts": prob_pcts,
            "mean": float(np.mean(y_prob_val)),
            "p95": float(np.percentile(y_prob_val, 95)),
        },
    }


def _psi_from_baseline_pcts(
    bin_edges: List[float],
    expected_pcts: List[float],
    actual_values: np.ndarray,
) -> float:
    """Compute PSI comparing incoming samples against precomputed reference bin proportions."""
    vals = np.asarray(actual_values, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0 or len(bin_edges) < 2:
        return 0.0
    edges = list(bin_edges)
    edges[0] = -np.inf
    edges[-1] = np.inf
    act_counts, _ = np.histogram(vals, bins=edges)
    eps = 1e-4
    exp_pct = np.clip(np.asarray(expected_pcts, dtype=np.float64), eps, None)
    act_pct = np.clip(act_counts / max(len(vals), 1), eps, None)
    if len(exp_pct) != len(act_pct):
        return 0.0
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def detect_drift(
    current_df: pd.DataFrame,
    current_probs: np.ndarray,
    reference_stats: Dict,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
) -> Dict:
    """Detect feature, null-rate, and prediction drift relative to training reference stats."""
    feature_reports = {}
    max_psi = 0.0
    drifted_features = []

    for col, ref in reference_stats.get("numeric_features", {}).items():
        if col not in current_df.columns:
            continue
        psi = _psi_from_baseline_pcts(
            ref["bin_edges"],
            ref["bin_pcts"],
            current_df[col].to_numpy(dtype=np.float64),
        )
        null_rate = float(current_df[col].isnull().mean())
        null_delta = null_rate - float(ref["null_rate"])
        status = "ALERT" if psi >= psi_alert else ("WARN" if psi >= psi_warn else "OK")
        if status != "OK":
            drifted_features.append(col)
        max_psi = max(max_psi, psi)
        feature_reports[col] = {
            "psi": round(psi, 4),
            "null_rate": round(null_rate, 4),
            "null_delta": round(null_delta, 4),
            "status": status,
        }

    pred_ref = reference_stats.get("prediction_ctr", {})
    pred_psi = _psi_from_baseline_pcts(
        pred_ref.get("bin_edges", [0.0, 1.0]),
        pred_ref.get("bin_pcts", [1.0]),
        current_probs,
    )
    pred_status = "ALERT" if pred_psi >= psi_alert else ("WARN" if pred_psi >= psi_warn else "OK")

    overall_status = (
        "ALERT"
        if (max_psi >= psi_alert or pred_psi >= psi_alert)
        else ("WARN" if (max_psi >= psi_warn or pred_psi >= psi_warn) else "OK")
    )

    return {
        "overall_status": overall_status,
        "max_feature_psi": round(max_psi, 4),
        "prediction_psi": round(pred_psi, 4),
        "prediction_status": pred_status,
        "mean_predicted_ctr": float(np.mean(current_probs)) if len(current_probs) else 0.0,
        "reference_mean_ctr": float(pred_ref.get("mean", 0.0)),
        "drifted_features": drifted_features,
        "features": feature_reports,
    }


def load_reference_stats(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_inference_log(log_path: str, entry: Dict) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
