"""Clinical & probabilistic evaluation utilities for 30-day readmission prediction."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select threshold maximizing F1 strictly on Validation (never Test)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1s = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-8)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def recall_at_top_fraction(y_true: np.ndarray, y_prob: np.ndarray, top_frac: float = 0.20) -> float:
    """Operational hospital metric: fraction of 30d readmissions caught in top X% alerts."""
    n = len(y_true)
    total_pos = int(np.sum(y_true))
    if n == 0 or total_pos == 0:
        return 0.0
    k = max(int(np.ceil(n * top_frac)), 1)
    top_idx = np.argsort(y_prob)[::-1][:k]
    return float(np.sum(y_true[top_idx]) / total_pos)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute complete discrimination, calibration, and clinical alert metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= threshold).astype(np.int64)

    return {
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(expected_calibration_error(y_true, y_prob), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "recall_at_top10pct": round(recall_at_top_fraction(y_true, y_prob, 0.10), 4),
        "recall_at_top20pct": round(recall_at_top_fraction(y_true, y_prob, 0.20), 4),
        "threshold": round(float(threshold), 4),
    }


def evaluate_subgroups(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subgroup_cols: Iterable[str] = ("age_group_eval", "gender", "race"),
    min_count: int = 50,
) -> List[Dict[str, Any]]:
    """Evaluate AUROC, AUPRC, and Brier score across clinical demographic slices."""
    rows: List[Dict[str, Any]] = []
    for col in subgroup_cols:
        if col not in df.columns:
            continue
        vals = df[col].astype(str)
        for val, idx in vals.groupby(vals).groups.items():
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            if len(idx_arr) < min_count:
                continue
            ys = y_true[idx_arr]
            ps = y_prob[idx_arr]
            if len(np.unique(ys)) < 2:
                continue
            rows.append(
                {
                    "subgroup_type": col,
                    "subgroup_value": val,
                    "n_encounters": int(len(idx_arr)),
                    "positive_rate": round(float(np.mean(ys)), 4),
                    "auroc": round(float(roc_auc_score(ys, ps)), 4),
                    "auprc": round(float(average_precision_score(ys, ps)), 4),
                    "brier_score": round(float(brier_score_loss(ys, ps)), 4),
                }
            )
    return rows
