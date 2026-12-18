from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def calibration_curve_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> List[Dict[str, float]]:
    """Return reliability-diagram bin averages for visualization."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1 - 1e-7)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    rows = []
    for i in range(len(edges) - 1):
        low, high = edges[i], edges[i + 1]
        mask = (y_prob >= low) & (y_prob < high if i < len(edges) - 2 else y_prob <= high)
        if mask.sum() > 0:
            rows.append(
                {
                    "mean_predicted_ctr": float(y_prob[mask].mean()),
                    "observed_ctr": float(y_true[mask].mean()),
                    "count": int(mask.sum()),
                }
            )
    return rows


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick the probability threshold maximizing F1 on validation probabilities."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.02, 0.50, 49):
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def evaluate_ctr_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.15,
) -> Dict[str, float]:
    """Compute ad-tech CTR ranking, calibration, and classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)

    base_ctr = float(y_true.mean())
    mean_pred_ctr = float(y_prob.mean())
    ll = float(log_loss(y_true, y_prob))
    baseline_ll = float(log_loss(y_true, np.full_like(y_prob, np.clip(base_ctr, 1e-7, 1 - 1e-7))))
    rig = float(1.0 - (ll / baseline_ll)) if baseline_ll > 0 else 0.0

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": ll,
        "rig": rig,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "actual_ctr": base_ctr,
        "mean_predicted_ctr": mean_pred_ctr,
        "calibration_ratio": float(mean_pred_ctr / base_ctr) if base_ctr > 0 else 0.0,
    }
