"""Leakage-safe data loading, cleaning, patient-grouped splitting, and Train-only EDA
for 30-Day Hospital Readmission Risk Prediction (Track A: UCI Diabetes 130-US Hospitals).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Expired / hospice discharge_disposition_id values from IDS_mapping.csv:
# 11: Expired
# 13: Hospice / home
# 14: Hospice / medical facility
# 19: Expired at home. Medicaid only, hospice.
# 20: Expired in a medical facility. Medicaid only, hospice.
# 21: Expired, place unknown. Medicaid only, hospice.
EXPIRED_HOSPICE_DISPOSITION_IDS = frozenset({11, 13, 14, 19, 20, 21})

INFORMATIVE_TEST_COLS = ("max_glu_serum", "A1Cresult")

DEFAULT_NUMERIC_COLS = (
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
)


def resolve_diabetes_data_dir() -> Path:
    """Locate diabetic_data.csv across local workspace or Kaggle /kaggle/input."""
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "data" / "raw",
        here.parent / "data" / "diabetes+130-us+hospitals+for+years+1999-2008",
        Path("/kaggle/working/readmission_prediction/data/raw"),
    ]
    for c in candidates:
        if (c / "diabetic_data.csv").exists():
            return c
    # Fallback recursive search in /kaggle/input if attached separately
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("diabetic_data.csv"):
            return p.parent
    raise FileNotFoundError(
        "Could not locate diabetic_data.csv in local data dirs or /kaggle/input."
    )


def parse_age_midpoint(age_str: Any) -> float:
    """Convert bracketed age '[70-80)' to numeric midpoint 75.0."""
    if not isinstance(age_str, str) or "-" not in age_str:
        return np.nan
    clean = age_str.strip("[]() ")
    parts = clean.split("-")
    if len(parts) != 2:
        return np.nan
    try:
        return (float(parts[0]) + float(parts[1])) / 2.0
    except ValueError:
        return np.nan


def age_subgroup(age_mid: float) -> str:
    """Map numeric age midpoint into clinical fairness evaluation subgroups."""
    if np.isnan(age_mid):
        return "Unknown"
    if age_mid < 50.0:
        return "<50"
    if age_mid <= 70.0:
        return "50-70"
    return ">70"


def load_raw_diabetes(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load diabetic_data.csv preserving literal 'None' test results and parsing '?' as NaN."""
    d_dir = Path(data_dir) if data_dir is not None else resolve_diabetes_data_dir()
    csv_path = d_dir / "diabetic_data.csv"
    df = pd.read_csv(csv_path, na_values=["?"], keep_default_na=False, low_memory=False)
    # Replace empty strings with NaN for consistent missingness handling
    df = df.replace("", np.nan)
    return df


def clean_base_cohort(
    df: pd.DataFrame, exclude_expired_hospice: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply row-level deterministic cleaning without fitting any distributional stats."""
    raw_rows = int(len(df))
    work = df.copy()

    # Deduplicate by encounter_id if duplicates exist
    work = work.drop_duplicates(subset=["encounter_id"]).reset_index(drop=True)
    after_dedup = int(len(work))

    # Exclude expired / hospice discharges so target reflects living discharged patients
    excluded_expired = 0
    if exclude_expired_hospice and "discharge_disposition_id" in work.columns:
        disp = pd.to_numeric(work["discharge_disposition_id"], errors="coerce")
        mask_keep = ~disp.isin(EXPIRED_HOSPICE_DISPOSITION_IDS)
        excluded_expired = int((~mask_keep).sum())
        work = work.loc[mask_keep].reset_index(drop=True)

    # Target: <30 day unplanned readmission
    work["target_readmit_30d"] = (work["readmitted"] == "<30").astype(np.int64)

    # Informative missingness indicator for weight (96.9% missing) before dropping raw weight
    if "weight" in work.columns:
        work["weight_was_measured"] = work["weight"].notna().astype(np.int8)
        work = work.drop(columns=["weight"])
    else:
        work["weight_was_measured"] = 0

    # Preserve 'None' / missing lab measurement status explicitly
    for col in INFORMATIVE_TEST_COLS:
        if col in work.columns:
            work[col] = (
                work[col]
                .fillna("Not_Measured")
                .replace({"None": "Not_Measured"})
                .astype(str)
            )

    # Standardize gender (drop or flag 'Unknown/Invalid' rare rows cleanly as 'Unknown')
    if "gender" in work.columns:
        work["gender"] = (
            work["gender"].fillna("Unknown").replace({"Unknown/Invalid": "Unknown"})
        )

    if "race" in work.columns:
        work["race"] = work["race"].fillna("Missing")

    # Age midpoint + subgroup
    work["age_midpoint"] = work["age"].map(parse_age_midpoint)
    work["age_group_eval"] = work["age_midpoint"].map(age_subgroup)

    # Ensure IDs and categorical text columns are clean strings
    for id_col in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        if id_col in work.columns:
            work[id_col] = pd.to_numeric(work[id_col], errors="coerce").fillna(-1).astype(int)

    for cat_col in ("payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"):
        if cat_col in work.columns:
            work[cat_col] = work[cat_col].fillna("Missing").astype(str)

    stats = {
        "raw_rows": raw_rows,
        "after_dedup_rows": after_dedup,
        "excluded_expired_hospice_rows": excluded_expired,
        "clean_cohort_rows": int(len(work)),
        "unique_patients": int(work["patient_nbr"].nunique()),
        "positive_30d_count": int(work["target_readmit_30d"].sum()),
        "positive_30d_rate": round(float(work["target_readmit_30d"].mean()), 5),
    }
    return work, stats


def split_patient_grouped(
    df: pd.DataFrame,
    group_col: str = "patient_nbr",
    target_col: str = "target_readmit_30d",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strictly partition encounters by patient_nbr (0 patient overlap across Train/Val/Test)."""
    if not np.isclose(train_frac + val_frac, 0.85, atol=0.14):
        if train_frac + val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must be < 1.0")

    patient_stats = df.groupby(group_col)[target_col].max()
    patients = patient_stats.index.to_numpy()
    p_targets = patient_stats.to_numpy()

    tr_pts, tmp_pts, _, tmp_targets = train_test_split(
        patients,
        p_targets,
        train_size=train_frac,
        stratify=p_targets,
        random_state=seed,
    )
    rel_val = val_frac / (1.0 - train_frac)
    va_pts, te_pts = train_test_split(
        tmp_pts,
        train_size=rel_val,
        stratify=tmp_targets,
        random_state=seed,
    )

    tr_set = set(tr_pts.tolist())
    va_set = set(va_pts.tolist())
    te_set = set(te_pts.tolist())
    assert tr_set.isdisjoint(va_set) and tr_set.isdisjoint(te_set) and va_set.isdisjoint(te_set)

    df_tr = df.loc[df[group_col].isin(tr_set)].reset_index(drop=True)
    df_va = df.loc[df[group_col].isin(va_set)].reset_index(drop=True)
    df_te = df.loc[df[group_col].isin(te_set)].reset_index(drop=True)
    return df_tr, df_va, df_te


@dataclass
class TrainNumericCleaner:
    """Fits median imputation and [1%, 99%] winsorization bounds strictly on Train."""

    cols: List[str] = field(default_factory=lambda: list(DEFAULT_NUMERIC_COLS))
    medians_: Dict[str, float] = field(default_factory=dict)
    lower_: Dict[str, float] = field(default_factory=dict)
    upper_: Dict[str, float] = field(default_factory=dict)

    def fit(self, df_train: pd.DataFrame) -> "TrainNumericCleaner":
        for col in self.cols:
            if col not in df_train.columns:
                continue
            s = pd.to_numeric(df_train[col], errors="coerce")
            med = float(s.median()) if s.notna().any() else 0.0
            s_filled = s.fillna(med)
            lo = float(np.percentile(s_filled, 1.0))
            hi = float(np.percentile(s_filled, 99.0))
            self.medians_[col] = med
            self.lower_[col] = lo
            self.upper_[col] = max(hi, lo)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col, med in self.medians_.items():
            if col not in out.columns:
                continue
            s = pd.to_numeric(out[col], errors="coerce").fillna(med)
            out[col] = np.clip(s, self.lower_[col], self.upper_[col])
        return out


def compute_train_eda(df_train: pd.DataFrame, cohort_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute EDA statistics strictly on the Training partition (no test/val peeking)."""
    num_summary = {}
    for col in DEFAULT_NUMERIC_COLS:
        if col in df_train.columns:
            s = pd.to_numeric(df_train[col], errors="coerce")
            num_summary[col] = {
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "median": round(float(s.median()), 3),
                "p95": round(float(np.nanpercentile(s, 95)), 3),
                "missing_rate": round(float(s.isna().mean()), 4),
            }

    target_by_age = (
        df_train.groupby("age_group_eval")["target_readmit_30d"]
        .agg(["count", "mean"])
        .to_dict(orient="index")
    )
    target_by_a1c = (
        df_train.groupby("A1Cresult")["target_readmit_30d"]
        .agg(["count", "mean"])
        .to_dict(orient="index")
    )
    return {
        "cohort_stats": cohort_stats,
        "train_rows": int(len(df_train)),
        "train_patients": int(df_train["patient_nbr"].nunique()),
        "train_positive_rate": round(float(df_train["target_readmit_30d"].mean()), 5),
        "numeric_summary": num_summary,
        "readmit_rate_by_age_group": target_by_age,
        "readmit_rate_by_A1C": target_by_a1c,
    }


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
