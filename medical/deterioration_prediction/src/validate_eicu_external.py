"""External cross-hospital validation on eICU-CRD Demo v2.0.1 (186 hospitals, 2,520 stays)
grouped strictly by uniquepid to prevent patient leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def resolve_eicu_demo_dir() -> Optional[Path]:
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here.parent / "data" / "eicu-collaborative-research-database-demo-2.0.1",
        here / "data" / "eicu-collaborative-research-database-demo-2.0.1",
        Path("/kaggle/working/eicu-collaborative-research-database-demo-2.0.1"),
    ]
    for c in candidates:
        if (c / "patient.csv.gz").exists():
            return c
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("patient.csv.gz"):
            if (p.parent / "vitalPeriodic.csv.gz").exists():
                return p.parent
    return None


def _parse_eicu_age(val: Any) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.startswith(">"):
        return 90.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def build_eicu_cohort(eicu_dir: Optional[Path] = None) -> pd.DataFrame:
    edir = eicu_dir if eicu_dir is not None else resolve_eicu_demo_dir()
    if edir is None:
        raise FileNotFoundError("eicu-collaborative-research-database-demo-2.0.1 not found.")

    pts = pd.read_csv(edir / "patient.csv.gz")
    pts = pts.loc[pts["hospitaldischargestatus"].isin(["Alive", "Expired"])].copy()
    pts["target_expire"] = (pts["hospitaldischargestatus"] == "Expired").astype(np.int64)
    pts["age_num"] = pts["age"].map(_parse_eicu_age).astype(np.float32)
    pts["gender_male"] = (pts["gender"].astype(str) == "Male").astype(np.float32)

    # First 24h (<= 1440 min) periodic vitals aggregation
    vp_cols = [
        "patientunitstayid",
        "observationoffset",
        "heartrate",
        "respiration",
        "sao2",
        "temperature",
        "systemicsystolic",
        "systemicdiastolic",
        "systemicmean",
    ]
    vp = pd.read_csv(edir / "vitalPeriodic.csv.gz", usecols=vp_cols)
    vp = vp.loc[(vp["observationoffset"] >= 0) & (vp["observationoffset"] <= 1440)]
    v_agg = vp.groupby("patientunitstayid").agg(
        hr_mean=("heartrate", "mean"),
        hr_std=("heartrate", "std"),
        rr_mean=("respiration", "mean"),
        spo2_min=("sao2", "min"),
        spo2_mean=("sao2", "mean"),
        temp_mean=("temperature", "mean"),
        sbp_min=("systemicsystolic", "min"),
        sbp_mean=("systemicsystolic", "mean"),
        map_min=("systemicmean", "min"),
    ).reset_index()

    # First 24h lab burden & count
    lab = pd.read_csv(edir / "lab.csv.gz", usecols=["patientunitstayid", "labresultoffset", "labresult"])
    lab = lab.loc[(lab["labresultoffset"] >= 0) & (lab["labresultoffset"] <= 1440)]
    l_agg = lab.groupby("patientunitstayid").agg(lab_count_24h=("labresult", "count")).reset_index()

    df = pts.merge(v_agg, on="patientunitstayid", how="left").merge(l_agg, on="patientunitstayid", how="left")
    df["lab_count_24h"] = df["lab_count_24h"].fillna(0.0).astype(np.float32)
    return df


def run_eicu_external_validation(seed: int = 42) -> Dict[str, Any]:
    df = build_eicu_cohort()
    feat_cols = [
        "age_num",
        "gender_male",
        "hr_mean",
        "hr_std",
        "rr_mean",
        "spo2_min",
        "spo2_mean",
        "temp_mean",
        "sbp_min",
        "sbp_mean",
        "map_min",
        "lab_count_24h",
    ]
    X = df[feat_cols].copy()
    y = df["target_expire"].to_numpy()
    groups = df["uniquepid"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))

    # Train-only median imputation
    meds = X.iloc[tr_idx].median()
    X_tr = X.iloc[tr_idx].fillna(meds)
    X_te = X.iloc[te_idx].fillna(meds)

    pos = max(int(y[tr_idx].sum()), 1)
    neg = max(int((1 - y[tr_idx]).sum()), 1)
    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg / pos,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X_tr, y[tr_idx])
    probs = model.predict_proba(X_te)[:, 1]

    res = {
        "dataset": "eICU-CRD Demo v2.0.1",
        "stays": int(len(df)),
        "unique_patients": int(df["uniquepid"].nunique()),
        "hospitals": int(df["hospitalid"].nunique()),
        "mortality_rate": round(float(np.mean(y)), 4),
        "test_auroc": round(float(roc_auc_score(y[te_idx], probs)), 4),
        "test_auprc": round(float(average_precision_score(y[te_idx], probs)), 4),
        "test_brier": round(float(brier_score_loss(y[te_idx], probs)), 4),
    }
    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "eicu_external_validation.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    print(json.dumps(run_eicu_external_validation(), indent=2))
