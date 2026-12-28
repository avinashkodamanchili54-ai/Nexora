"""Clinical Safety Evaluation: AUROC, AUPRC, PhysioNet 2019 Utility Score, Lead Time & Alarm Burden."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def physionet_utility_single_patient(labels: np.ndarray, preds: np.ndarray) -> tuple[float, float, float]:
    """Official PhysioNet/CinC Challenge 2019 Utility Score for one patient stay.

    Returns (observed_utility, best_possible_utility, inaction_utility).
    """
    dt_early, dt_optimal, dt_late = -12.0, -6.0, 3.0
    max_u_tp, min_u_fn, u_fp, u_tn = 1.0, -2.0, -0.05, 0.0

    n = len(labels)
    if np.any(labels):
        t_sepsis = int(np.argmax(labels)) - dt_optimal  # SepsisLabel starts 6h before t_sepsis
        is_septic = True
    else:
        t_sepsis = float("inf")
        is_septic = False

    def _score(pred_vec: np.ndarray) -> float:
        u = 0.0
        for t in range(n):
            p = int(pred_vec[t])
            if is_septic:
                if t <= t_sepsis + dt_late:
                    if t < t_sepsis + dt_early:
                        u += u_fp if p == 1 else u_tn
                    elif t <= t_sepsis + dt_optimal:
                        slope = (max_u_tp - 0.0) / (dt_optimal - dt_early)
                        u += (slope * (t - (t_sepsis + dt_early))) if p == 1 else 0.0
                    else:
                        slope_tp = (0.0 - max_u_tp) / (dt_late - dt_optimal)
                        u_tp = max_u_tp + slope_tp * (t - (t_sepsis + dt_optimal))
                        slope_fn = min_u_fn / (dt_late - dt_optimal)
                        u_fn = slope_fn * (t - (t_sepsis + dt_optimal))
                        u += u_tp if p == 1 else u_fn
            else:
                u += u_fp if p == 1 else u_tn
        return u

    best_pred = np.zeros(n, dtype=int)
    if is_septic:
        for t in range(n):
            if t_sepsis + dt_early <= t <= t_sepsis + dt_late:
                best_pred[t] = 1

    return _score(preds), _score(best_pred), _score(np.zeros(n, dtype=int))


def evaluate_clinical_predictions(
    patient_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    ages: np.ndarray | None = None,
) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    spec = tn / max(tn + fp, 1)

    df = pd.DataFrame({"pid": patient_ids, "y": y_true, "p": preds})
    obs_sum, opt_sum, inac_sum = 0.0, 0.0, 0.0
    lead_times = []
    non_septic_fp_hours, non_septic_total_hours = 0, 0

    for _, g in df.groupby("pid", sort=False):
        yl = g["y"].to_numpy()
        pl = g["p"].to_numpy()
        u_o, u_b, u_i = physionet_utility_single_patient(yl, pl)
        obs_sum += u_o
        opt_sum += u_b
        inac_sum += u_i

        if np.any(yl):
            onset_idx = int(np.argmax(yl)) + 6  # true clinical onset approx 6h after SepsisLabel=1
            first_alert = np.where(pl == 1)[0]
            if len(first_alert) > 0 and first_alert[0] <= onset_idx:
                lead_times.append(float(onset_idx - first_alert[0]))
        else:
            non_septic_fp_hours += int(pl.sum())
            non_septic_total_hours += len(pl)

    norm_utility = (obs_sum - inac_sum) / max(opt_sum - inac_sum, 1e-6)
    fa_per_patient_day = (non_septic_fp_hours / max(non_septic_total_hours, 1)) * 24.0

    res = {
        "AUROC": round(float(roc_auc_score(y_true, probs)), 4),
        "AUPRC": round(float(average_precision_score(y_true, probs)), 4),
        "Utility_Score": round(float(norm_utility), 4),
        "Sensitivity": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "Specificity": round(float(spec), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "Brier": round(float(brier_score_loss(y_true, probs)), 4),
        "Median_Lead_Hrs": round(float(np.median(lead_times)), 1) if lead_times else 0.0,
        "False_Alarms_Per_Day": round(float(fa_per_patient_day), 2),
        "Threshold": round(float(threshold), 3),
    }

    if ages is not None:
        slices = {}
        for label, mask in [("<50", ages < 50), ("50-70", (ages >= 50) & (ages <= 70)), (">70", ages > 70)]:
            if mask.sum() > 0 and len(np.unique(y_true[mask])) > 1:
                slices[label] = round(float(roc_auc_score(y_true[mask], probs[mask])), 4)
        res["Age_AUROC_Slices"] = slices

    return res
