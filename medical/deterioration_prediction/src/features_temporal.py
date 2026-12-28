"""Strictly Causal Temporal Feature Engineering for PhysioNet 2019 Early Sepsis Warning.

Zero Data Leakage Guarantees:
1. Patient-level split BEFORE any median/scaler computation (`training_setA` -> 70/15/15;
   `training_setB` -> untouched Hospital B external validation).
2. All forward-fills (`ffill()`), rolling windows, and deltas operate strictly on past/current
   hours (`<= t`) inside each individual patient's ICU stay.
"""

from pathlib import Path
import numpy as np
import pandas as pd

VITAL_COLS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LAB_COLS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
DEMO_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
KEY_DYNAMIC = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
KEY_LABS = ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total"]


def get_patient_splits(raw_dir: Path, seed: int = 42, max_patients_a: int | None = None, max_patients_b: int | None = None):
    set_a = sorted((raw_dir / "training_setA").glob("*.psv"))
    set_b = sorted((raw_dir / "training_setB").glob("*.psv"))
    if max_patients_a is not None:
        set_a = set_a[:max_patients_a]
    if max_patients_b is not None:
        set_b = set_b[:max_patients_b]

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(set_a))
    n_tr = int(0.70 * len(set_a))
    n_va = int(0.85 * len(set_a))

    tr_files = [set_a[i] for i in idx[:n_tr]]
    va_files = [set_a[i] for i in idx[n_tr:n_va]]
    te_files = [set_a[i] for i in idx[n_va:]]
    return tr_files, va_files, te_files, set_b


def engineer_patient_causal(df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    """Compute strictly causal (<= t) clinical features for a single ICU stay."""
    out = pd.DataFrame(index=df.index)
    out["patient_id"] = patient_id
    out["SepsisLabel"] = df["SepsisLabel"].astype(np.int8)

    # Measurement indicators & hours since last measurement (informative missingness)
    for col in KEY_DYNAMIC + KEY_LABS:
        measured = df[col].notna().astype(np.int8)
        out[f"{col}_measured"] = measured
        # Causal hours since last measurement
        arr = measured.to_numpy()
        hrs = np.zeros(len(arr), dtype=np.float32)
        last = -1
        for i, m in enumerate(arr):
            if m == 1:
                last = i
                hrs[i] = 0.0
            else:
                hrs[i] = float(i - last) if last >= 0 else 48.0
        out[f"{col}_hrs_since"] = hrs

    # Causal past-only forward fill
    ff = df[VITAL_COLS + LAB_COLS + DEMO_COLS].ffill()
    for col in VITAL_COLS + LAB_COLS + DEMO_COLS:
        out[col] = ff[col].astype(np.float32)

    # Temporal deltas & 6h causal rolling statistics on key vitals
    for col in KEY_DYNAMIC:
        s = ff[col].astype(np.float32)
        out[f"{col}_diff1"] = s.diff(1).fillna(0.0)
        out[f"{col}_diff3"] = s.diff(3).fillna(0.0)
        out[f"{col}_diff6"] = s.diff(6).fillna(0.0)
        out[f"{col}_roll6_mean"] = s.rolling(6, min_periods=1).mean()
        out[f"{col}_roll6_std"] = s.rolling(6, min_periods=1).std().fillna(0.0)
        out[f"{col}_roll6_min"] = s.rolling(6, min_periods=1).min()
        out[f"{col}_roll6_max"] = s.rolling(6, min_periods=1).max()

    # Clinical physiology & SIRS-like composite indicators
    sbp_safe = np.maximum(out["SBP"].fillna(110.0), 40.0)
    out["Shock_Index"] = (out["HR"] / sbp_safe).astype(np.float32)
    out["Pulse_Pressure"] = (out["SBP"] - out["DBP"]).astype(np.float32)
    out["O2_deficit"] = (100.0 - out["O2Sat"]).astype(np.float32)
    out["Temp_abs_dev"] = np.abs(out["Temp"] - 37.0).astype(np.float32)
    out["SIRS_proxy"] = (
        (out["HR"] > 90).astype(np.int8)
        + (out["Resp"] > 20).astype(np.int8)
        + ((out["Temp"] > 38.0) | (out["Temp"] < 36.0)).astype(np.int8)
        + ((out["WBC"] > 12.0) | (out["WBC"] < 4.0)).astype(np.int8)
    ).astype(np.int8)
    return out


def build_feature_table(files: list[Path], train_medians: dict[str, float] | None = None):
    frames = []
    for p in files:
        df = pd.read_csv(p, sep="|")
        frames.append(engineer_patient_causal(df, p.stem))
    full = pd.concat(frames, axis=0, ignore_index=True)

    meta_cols = ["patient_id", "SepsisLabel"]
    feat_cols = [c for c in full.columns if c not in meta_cols]

    if train_medians is None:
        train_medians = {c: float(full[c].median()) if full[c].notna().any() else 0.0 for c in feat_cols}

    for c in feat_cols:
        full[c] = full[c].fillna(train_medians.get(c, 0.0)).astype(np.float32)

    return full, feat_cols, train_medians
