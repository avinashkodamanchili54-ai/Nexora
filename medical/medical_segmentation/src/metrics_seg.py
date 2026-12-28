"""Clinical segmentation evaluation metrics: Dice (DSC), IoU, Precision, Recall,
Specificity, 95th-Percentile Hausdorff Distance (HD95), Area Error, and Subgroup Slices.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt


def compute_hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute symmetric 95th-percentile Hausdorff Distance in pixels."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float(np.linalg.norm(p.shape))

    p_border = p ^ binary_erosion(p, border_value=0)
    g_border = g ^ binary_erosion(g, border_value=0)
    if not p_border.any():
        p_border = p
    if not g_border.any():
        g_border = g

    dt_g = distance_transform_edt(~g_border)
    dt_p = distance_transform_edt(~p_border)
    d_pg = dt_g[p_border]
    d_gp = dt_p[g_border]
    all_dists = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_dists, 95))


def compute_seg_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> Dict[str, float]:
    """Compute single-image clinical segmentation metrics."""
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    tn = float(np.logical_and(~p, ~g).sum())

    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
    iou = tp / max(tp + fp + fn, 1e-8)
    prec = tp / max(tp + fp, 1e-8)
    rec = tp / max(tp + fn, 1e-8)
    spec = tn / max(tn + fp, 1e-8)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    area_pred = tp + fp
    area_gt = max(tp + fn, 1.0)
    area_err_pct = abs(area_pred - area_gt) / area_gt * 100.0
    hd95 = compute_hd95(p, g)

    return {
        "dice": dice,
        "iou": iou,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "pixel_acc": acc,
        "area_error_pct": area_err_pct,
        "hd95_px": hd95,
    }


def tune_threshold_on_val(probs_val: np.ndarray, gts_val: np.ndarray) -> float:
    """Select probability threshold maximizing Validation mean Dice."""
    best_thr, best_dice = 0.5, -1.0
    for thr in np.linspace(0.25, 0.75, 11):
        dices = []
        for i in range(len(probs_val)):
            pred = probs_val[i] >= thr
            gt = gts_val[i] > 0.5
            tp = float(np.logical_and(pred, gt).sum())
            denom = float(pred.sum() + gt.sum())
            dices.append((2.0 * tp) / max(denom, 1e-8))
        mean_d = float(np.mean(dices))
        if mean_d > best_dice:
            best_dice = mean_d
            best_thr = float(thr)
    return round(best_thr, 3)


def evaluate_dataset(
    probs: np.ndarray,
    gts: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float,
    model_name: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate overall metrics + cohort (Montgomery vs Shenzhen) & TB subgroups."""
    per_img = [compute_seg_metrics(probs[i] >= threshold, gts[i] > 0.5) for i in range(len(probs))]
    m_df = pd.DataFrame(per_img)

    summary = {
        "model": model_name,
        "threshold": round(float(threshold), 3),
        "n_images": int(len(m_df)),
        "dice_mean": round(float(m_df["dice"].mean()), 4),
        "dice_std": round(float(m_df["dice"].std()), 4),
        "iou_mean": round(float(m_df["iou"].mean()), 4),
        "precision_mean": round(float(m_df["precision"].mean()), 4),
        "recall_mean": round(float(m_df["recall"].mean()), 4),
        "specificity_mean": round(float(m_df["specificity"].mean()), 4),
        "pixel_acc_mean": round(float(m_df["pixel_acc"].mean()), 4),
        "hd95_px_mean": round(float(m_df["hd95_px"].mean()), 2),
        "area_error_pct_mean": round(float(m_df["area_error_pct"].mean()), 2),
    }

    sg_rows: List[Dict[str, Any]] = []
    work = meta_df.reset_index(drop=True)
    for col in ("cohort", "tb_label"):
        if col not in work.columns:
            continue
        for val, idxs in work.groupby(col).groups.items():
            idx_list = list(idxs)
            if len(idx_list) < 2:
                continue
            sub = m_df.iloc[idx_list]
            sg_rows.append(
                {
                    "model": model_name,
                    "subgroup_type": col,
                    "subgroup_value": str(val),
                    "n_images": int(len(sub)),
                    "dice_mean": round(float(sub["dice"].mean()), 4),
                    "iou_mean": round(float(sub["iou"].mean()), 4),
                    "hd95_px_mean": round(float(sub["hd95_px"].mean()), 2),
                }
            )
    return summary, sg_rows
