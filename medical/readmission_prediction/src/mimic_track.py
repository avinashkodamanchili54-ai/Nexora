"""Track B (All-Cause MIMIC-IV Demo/Full EHR) and Track C (Optional Kaggle India
Hospital Readmission Dataset) cohort builders and benchmark trainers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def resolve_mimic_hosp_dir() -> Optional[Path]:
    """Locate MIMIC-IV hosp/ directory (demo or full) locally or in /kaggle/input."""
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "data" / "raw" / "mimic-iv-demo" / "hosp",
        here.parent / "deterioration_prediction" / "data" / "raw" / "mimic-iv-clinical-database-demo-2.2" / "hosp",
        Path("/kaggle/working/readmission_prediction/data/raw/mimic-iv-demo/hosp"),
    ]
    for c in candidates:
        if (c / "admissions.csv").exists() and (c / "patients.csv").exists():
            return c
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("admissions.csv"):
            if (p.parent / "patients.csv").exists():
                return p.parent
    return None


def resolve_india_readmission_csv() -> Optional[Path]:
    """Auto-detect Kaggle's India Hospital Readmission Dataset in /kaggle/input or data/raw."""
    here = Path(__file__).resolve().parent.parent
    local_raw = here / "data" / "raw"
    search_roots = [local_raw, Path("/kaggle/input")]
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*.csv"):
            name = p.name.lower()
            if "india" in name and ("readmission" in name or "hospital" in name):
                return p
            if "readmission" in name and "diabetic" not in name:
                return p
    return None


def build_mimic_allcause_cohort(hosp_dir: Optional[Path] = None) -> pd.DataFrame:
    """Construct all-cause 30-day unplanned readmission cohort from MIMIC-IV hosp tables.

    Excludes in-hospital deaths (hospital_expire_flag == 1) and computes next unplanned
    admission within <= 30.0 days per subject_id.
    """
    hdir = hosp_dir if hosp_dir is not None else resolve_mimic_hosp_dir()
    if hdir is None:
        raise FileNotFoundError("MIMIC-IV hosp/ directory not found.")

    adm = pd.read_csv(hdir / "admissions.csv")
    pts = pd.read_csv(hdir / "patients.csv")
    dx = pd.read_csv(hdir / "diagnoses_icd.csv")

    adm["admittime"] = pd.to_datetime(adm["admittime"], errors="coerce")
    adm["dischtime"] = pd.to_datetime(adm["dischtime"], errors="coerce")
    adm = adm.dropna(subset=["admittime", "dischtime"]).copy()
    adm = adm.sort_values(["subject_id", "admittime"]).reset_index(drop=True)

    # Next admission per patient (strictly future for label creation only)
    grp = adm.groupby("subject_id", sort=False)
    next_admit = grp["admittime"].shift(-1)
    next_type = grp["admission_type"].shift(-1).fillna("")
    days_to_next = (next_admit - adm["dischtime"]).dt.total_seconds() / 86400.0

    # Unplanned 30-day readmission: next admit within [0, 30] days and not elective
    is_readmit_30d = (
        days_to_next.notna()
        & (days_to_next >= 0.0)
        & (days_to_next <= 30.0)
        & (~next_type.astype(str).str.upper().str.contains("ELECTIVE", na=False))
    )
    adm["target_readmit_30d"] = is_readmit_30d.astype(np.int64)

    # Exclude expired index admissions (cannot be readmitted)
    adm = adm.loc[adm["hospital_expire_flag"].fillna(0).astype(int) == 0].reset_index(drop=True)

    # Prior utilization features strictly from past admissions
    grp_clean = adm.groupby("subject_id", sort=False)
    adm["prior_admissions"] = grp_clean.cumcount().astype(np.float32)
    adm["los_days"] = np.clip(
        (adm["dischtime"] - adm["admittime"]).dt.total_seconds() / 86400.0, 0.0, 365.0
    ).astype(np.float32)
    adm["ed_wait_hours"] = np.where(
        adm["edregtime"].notna() & adm["edouttime"].notna(),
        (
            pd.to_datetime(adm["edouttime"], errors="coerce")
            - pd.to_datetime(adm["edregtime"], errors="coerce")
        ).dt.total_seconds()
        / 3600.0,
        0.0,
    ).astype(np.float32)
    adm["is_emergency_admit"] = (
        adm["admission_type"].astype(str).str.upper().str.contains("EMER|URGENT", regex=True)
    ).astype(np.float32)

    # Aggregate diagnoses count & primary ICD prefix per hadm_id
    dx_agg = (
        dx.sort_values(["hadm_id", "seq_num"])
        .groupby("hadm_id")
        .agg(num_diagnoses=("icd_code", "count"), primary_icd=("icd_code", "first"))
        .reset_index()
    )
    adm = adm.merge(dx_agg, on="hadm_id", how="left")
    adm["num_diagnoses"] = adm["num_diagnoses"].fillna(0).astype(np.float32)

    # Aggregate abnormal lab count from labevents.csv if present
    lab_path = hdir / "labevents.csv"
    if lab_path.exists():
        # Read only needed columns for memory efficiency if scaling to full MIMIC-IV
        labs = pd.read_csv(lab_path, usecols=["hadm_id", "flag"], low_memory=False)
        labs = labs.dropna(subset=["hadm_id"])
        labs["is_abnormal"] = (labs["flag"].astype(str).str.lower() == "abnormal").astype(np.int32)
        lab_agg = (
            labs.groupby("hadm_id")
            .agg(total_labs=("is_abnormal", "count"), abnormal_labs=("is_abnormal", "sum"))
            .reset_index()
        )
        adm = adm.merge(lab_agg, on="hadm_id", how="left")
    else:
        adm["total_labs"] = 0.0
        adm["abnormal_labs"] = 0.0

    adm["total_labs"] = adm["total_labs"].fillna(0.0).astype(np.float32)
    adm["abnormal_labs"] = adm["abnormal_labs"].fillna(0.0).astype(np.float32)
    adm["abnormal_lab_ratio"] = (
        adm["abnormal_labs"] / np.maximum(adm["total_labs"], 1.0)
    ).astype(np.float32)

    # Merge patient demographics
    adm = adm.merge(pts[["subject_id", "gender", "anchor_age"]], on="subject_id", how="left")
    adm["gender_male"] = (adm["gender"].astype(str) == "M").astype(np.float32)
    adm["anchor_age"] = pd.to_numeric(adm["anchor_age"], errors="coerce").fillna(60.0).astype(np.float32)
    return adm


def run_mimic_baseline_benchmark(hosp_dir: Optional[Path] = None, seed: int = 42) -> Dict[str, Any]:
    """Run patient-grouped LightGBM baseline benchmark on Track B (MIMIC-IV)."""
    import lightgbm as lgb

    df = build_mimic_allcause_cohort(hosp_dir=hosp_dir)
    feat_cols = [
        "anchor_age",
        "gender_male",
        "los_days",
        "ed_wait_hours",
        "is_emergency_admit",
        "prior_admissions",
        "num_diagnoses",
        "total_labs",
        "abnormal_labs",
        "abnormal_lab_ratio",
    ]
    cat_cols = ["admission_type", "discharge_location", "insurance", "race"]
    work = df[feat_cols + cat_cols].copy()
    for c in cat_cols:
        work[c] = work[c].fillna("Missing").astype("category")

    y = df["target_readmit_30d"].to_numpy()
    groups = df["subject_id"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_idx, te_idx = next(gss.split(work, y, groups))

    # Guard against tiny demo edge cases if split lacks positives
    if len(np.unique(y[te_idx])) < 2 or len(np.unique(y[tr_idx])) < 2:
        return {
            "track": "Track B (MIMIC-IV)",
            "rows": int(len(df)),
            "subjects": int(df["subject_id"].nunique()),
            "positive_rate": round(float(np.mean(y)), 4),
            "status": "insufficient_positives_in_demo_split",
        }

    pos = max(int(np.sum(y[tr_idx] == 1)), 1)
    neg = max(int(np.sum(y[tr_idx] == 0)), 1)
    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=5,
        scale_pos_weight=neg / pos,
        random_state=seed,
        verbose=-1,
    )
    model.fit(work.iloc[tr_idx], y[tr_idx])
    probs = model.predict_proba(work.iloc[te_idx])[:, 1]
    return {
        "track": "Track B (MIMIC-IV)",
        "rows": int(len(df)),
        "subjects": int(df["subject_id"].nunique()),
        "positive_rate": round(float(np.mean(y)), 4),
        "test_auroc": round(float(roc_auc_score(y[te_idx], probs)), 4),
        "test_auprc": round(float(average_precision_score(y[te_idx], probs)), 4),
        "test_brier": round(float(brier_score_loss(y[te_idx], probs)), 4),
    }


def run_india_hook_benchmark(seed: int = 42) -> Dict[str, Any]:
    """Optional Track C: Benchmark Kaggle India Hospital Readmission Dataset if attached."""
    csv_path = resolve_india_readmission_csv()
    if csv_path is None:
        return {
            "track": "Track C (India Hospital Readmission)",
            "status": "not_attached_in_kaggle_input",
        }

    import lightgbm as lgb

    df = pd.read_csv(csv_path, low_memory=False)
    # Identify target column heuristically
    target_candidates = [c for c in df.columns if "readmit" in c.lower() or "target" in c.lower()]
    if not target_candidates:
        return {
            "track": "Track C (India Hospital Readmission)",
            "path": str(csv_path),
            "status": "target_column_not_found",
        }
    tcol = target_candidates[0]
    y_raw = df[tcol]
    if y_raw.dtype == object:
        y = y_raw.astype(str).str.lower().isin(["1", "yes", "true", "<30", "readmitted"]).astype(np.int64).to_numpy()
    else:
        y = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(np.int64).to_numpy()

    drop_cols = {tcol}
    id_cols = [c for c in df.columns if "patient" in c.lower() or "id" == c.lower()]
    group_col = id_cols[0] if id_cols else None
    drop_cols.update(id_cols)

    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = X[col].fillna("Missing").astype("category")
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    if group_col and group_col in df.columns:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        tr_idx, te_idx = next(gss.split(X, y, df[group_col].to_numpy()))
    else:
        n = len(X)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        cut = int(0.8 * n)
        tr_idx, te_idx = perm[:cut], perm[cut:]

    pos = max(int(np.sum(y[tr_idx] == 1)), 1)
    neg = max(int(np.sum(y[tr_idx] == 0)), 1)
    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=neg / pos,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X.iloc[tr_idx], y[tr_idx])
    probs = model.predict_proba(X.iloc[te_idx])[:, 1]
    return {
        "track": "Track C (India Hospital Readmission)",
        "path": str(csv_path),
        "rows": int(len(df)),
        "positive_rate": round(float(np.mean(y)), 4),
        "test_auroc": round(float(roc_auc_score(y[te_idx], probs)), 4),
        "test_auprc": round(float(average_precision_score(y[te_idx], probs)), 4),
        "test_brier": round(float(brier_score_loss(y[te_idx], probs)), 4),
    }
