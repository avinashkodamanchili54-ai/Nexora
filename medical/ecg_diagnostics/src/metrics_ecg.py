"""Clinical multi-label (PTB-XL) and multi-class (MIT-BIH) evaluation metrics."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def tune_multilabel_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Select per-class F1-maximizing thresholds strictly on Validation."""
    n_cls = y_true.shape[1]
    thrs = np.full(n_cls, 0.5, dtype=np.float32)
    for c in range(n_cls):
        if len(np.unique(y_true[:, c])) < 2:
            continue
        p, r, t = precision_recall_curve(y_true[:, c], y_prob[:, c])
        if len(t) == 0:
            continue
        f1 = (2 * p[:-1] * r[:-1]) / np.maximum(p[:-1] + r[:-1], 1e-8)
        thrs[c] = float(t[int(np.argmax(f1))])
    return thrs


def evaluate_multilabel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Iterable[str],
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Compute Macro & per-class AUROC, AUPRC, Brier, and F1."""
    names = list(class_names)
    thrs = thresholds if thresholds is not None else np.full(len(names), 0.5, dtype=np.float32)
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)

    per_class: List[Dict[str, Any]] = []
    aurocs, auprcs, briers, f1s = [], [], [], []
    for i, name in enumerate(names):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        pred = (yp >= thrs[i]).astype(np.int64)
        auroc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan
        auprc = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan
        brier = float(brier_score_loss(yt, yp))
        f1 = float(f1_score(yt, pred, zero_division=0))
        if not np.isnan(auroc):
            aurocs.append(auroc)
        if not np.isnan(auprc):
            auprcs.append(auprc)
        briers.append(brier)
        f1s.append(f1)
        per_class.append(
            {
                "class": name,
                "prevalence": round(float(yt.mean()), 4),
                "auroc": round(auroc, 4),
                "auprc": round(auprc, 4),
                "brier": round(brier, 4),
                "f1": round(f1, 4),
                "threshold": round(float(thrs[i]), 4),
            }
        )

    summary = {
        "macro_auroc": round(float(np.mean(aurocs)), 4) if aurocs else 0.0,
        "macro_auprc": round(float(np.mean(auprcs)), 4) if auprcs else 0.0,
        "mean_brier": round(float(np.mean(briers)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
    }
    return summary, per_class


def evaluate_ptbxl_subgroups(
    df_meta: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray
) -> List[Dict[str, Any]]:
    """Slice Macro AUROC across age (<50, 50-70, >70) and sex subgroups."""
    work = df_meta.copy()
    ages = pd.to_numeric(work["age"], errors="coerce").fillna(60.0)
    work["age_band"] = np.where(ages < 50, "<50", np.where(ages <= 70, "50-70", ">70"))
    work["sex_label"] = np.where(work["sex_male"] == 1, "Male", "Female")

    rows: List[Dict[str, Any]] = []
    for col in ("age_band", "sex_label"):
        for val in sorted(work[col].unique()):
            mask = (work[col] == val).to_numpy()
            if mask.sum() < 40:
                continue
            yt = y_true[mask]
            yp = y_prob[mask]
            cls_aucs = [
                float(roc_auc_score(yt[:, c], yp[:, c]))
                for c in range(yt.shape[1])
                if len(np.unique(yt[:, c])) > 1
            ]
            rows.append(
                {
                    "subgroup_type": col,
                    "subgroup_value": val,
                    "n_records": int(mask.sum()),
                    "macro_auroc": round(float(np.mean(cls_aucs)), 4) if cls_aucs else 0.0,
                }
            )
    return rows


def evaluate_multiclass(
    y_true: np.ndarray, y_prob: np.ndarray, class_names: Iterable[str]
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Evaluate AAMI 5-class beat classification on MIT-BIH DS2."""
    names = list(class_names)
    y_pred = np.argmax(y_prob, axis=1)
    present = sorted(np.unique(y_true).tolist())
    auroc_ovr = 0.0
    if len(present) > 1:
        try:
            auroc_ovr = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=list(range(len(names))))
            )
        except Exception:
            auroc_ovr = 0.0

    summary = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "macro_auroc_ovr": round(auroc_ovr, 4),
    }
    report = classification_report(
        y_true, y_pred, labels=list(range(len(names))), target_names=names, output_dict=True, zero_division=0
    )
    return summary, report
