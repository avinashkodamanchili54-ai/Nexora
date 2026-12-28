"""Leakage-safe EDA, signal cleaning, Train-only normalization, and patient-grouped
splits for PTB-XL (12-lead ECG) and MIT-BIH Arrhythmia (2-lead ECG).
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
AAMI_CLASSES = ("N", "S", "V", "F", "Q")

# AAMI EC57 standard beat symbol mapping
AAMI_SYMBOL_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

# Standard inter-patient DS1 / DS2 split (excludes paced 102, 104, 107, 217)
MITDB_DS1 = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)
MITDB_DS2 = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)


def resolve_ptbxl_dir() -> Path:
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "data" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
        here.parent / "data" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
        Path("/kaggle/working/ecg_diagnostics/data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"),
    ]
    for c in candidates:
        if (c / "ptbxl_database.csv").exists():
            return c
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("ptbxl_database.csv"):
            return p.parent
    raise FileNotFoundError("ptbxl_database.csv not found.")


def resolve_mitdb_dir() -> Path:
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "data" / "mit-bih-arrhythmia-database-1.0.0",
        here.parent / "data" / "mit-bih-arrhythmia-database-1.0.0",
        Path("/kaggle/working/ecg_diagnostics/data/mit-bih-arrhythmia-database-1.0.0"),
    ]
    for c in candidates:
        if (c / "100.dat").exists():
            return c
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("100.dat"):
            return p.parent
    raise FileNotFoundError("MIT-BIH 100.dat not found.")


def load_ptbxl_metadata(ptb_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """Load ptbxl_database.csv and map scp_codes into 5 diagnostic superclasses."""
    pdir = Path(ptb_dir) if ptb_dir is not None else resolve_ptbxl_dir()
    df = pd.read_csv(pdir / "ptbxl_database.csv", index_col="ecg_id")
    scp_df = pd.read_csv(pdir / "scp_statements.csv", index_col=0)
    diag_map = scp_df.loc[scp_df["diagnostic"] == 1, "diagnostic_class"].to_dict()

    raw_rows = int(len(df))
    df["scp_dict"] = df["scp_codes"].apply(ast.literal_eval)

    y_mat = np.zeros((len(df), len(SUPERCLASSES)), dtype=np.float32)
    cls_to_idx = {c: i for i, c in enumerate(SUPERCLASSES)}
    for row_i, d in enumerate(df["scp_dict"]):
        for code in d.keys():
            sc = diag_map.get(code)
            if sc in cls_to_idx:
                y_mat[row_i, cls_to_idx[sc]] = 1.0

    keep_mask = y_mat.sum(axis=1) > 0
    df = df.loc[keep_mask].copy()
    y_mat = y_mat[keep_mask]

    # Signal quality & clinical flags
    for qcol in ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "pacemaker"):
        df[f"{qcol}_flag"] = df[qcol].notna().astype(np.float32)
    df["sex_male"] = (pd.to_numeric(df["sex"], errors="coerce").fillna(0) == 0).astype(np.float32)

    stats = {
        "raw_records": raw_rows,
        "diagnostic_records": int(len(df)),
        "dropped_non_diagnostic": int(raw_rows - len(df)),
        "unique_patients": int(df["patient_id"].nunique()),
        "class_positives": {c: int(y_mat[:, i].sum()) for i, c in enumerate(SUPERCLASSES)},
    }
    return df, y_mat, stats


def split_ptbxl_official(
    df: pd.DataFrame, y_mat: np.ndarray
) -> Tuple[Tuple[pd.DataFrame, np.ndarray], Tuple[pd.DataFrame, np.ndarray], Tuple[pd.DataFrame, np.ndarray]]:
    """Split strictly via official patient-stratified strat_fold: 1-8 Train, 9 Val, 10 Test."""
    tr_mask = (df["strat_fold"] <= 8).to_numpy()
    va_mask = (df["strat_fold"] == 9).to_numpy()
    te_mask = (df["strat_fold"] == 10).to_numpy()

    df_tr, y_tr = df.loc[tr_mask].copy(), y_mat[tr_mask]
    df_va, y_va = df.loc[va_mask].copy(), y_mat[va_mask]
    df_te, y_te = df.loc[te_mask].copy(), y_mat[te_mask]

    p_tr = set(df_tr["patient_id"].tolist())
    p_va = set(df_va["patient_id"].tolist())
    p_te = set(df_te["patient_id"].tolist())
    assert p_tr.isdisjoint(p_va) and p_tr.isdisjoint(p_te) and p_va.isdisjoint(p_te)
    return (df_tr, y_tr), (df_va, y_va), (df_te, y_te)


@dataclass
class TrainMetadataCleaner:
    """Fits demographic medians & [1%, 99%] winsorization strictly on Train folds 1-8."""

    num_cols: Tuple[str, ...] = ("age", "height", "weight")
    medians_: Dict[str, float] = field(default_factory=dict)
    lower_: Dict[str, float] = field(default_factory=dict)
    upper_: Dict[str, float] = field(default_factory=dict)

    def fit(self, df_train: pd.DataFrame) -> "TrainMetadataCleaner":
        for col in self.num_cols:
            s = pd.to_numeric(df_train[col], errors="coerce")
            med = float(s.median()) if s.notna().any() else 0.0
            s_fill = s.fillna(med)
            self.medians_[col] = med
            self.lower_[col] = float(np.percentile(s_fill, 1.0))
            self.upper_[col] = float(np.percentile(s_fill, 99.0))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.num_cols:
            s = pd.to_numeric(out[col], errors="coerce")
            out[f"{col}_missing"] = s.isna().astype(np.float32)
            s = s.fillna(self.medians_[col])
            out[col] = np.clip(s, self.lower_[col], self.upper_[col]).astype(np.float32)
        h_m = np.maximum(out["height"].to_numpy(dtype=np.float32) / 100.0, 0.5)
        out["bmi_est"] = np.clip(out["weight"].to_numpy(dtype=np.float32) / (h_m ** 2), 10.0, 70.0)
        out["age_x_sex"] = out["age"].to_numpy(dtype=np.float32) * out["sex_male"].to_numpy(dtype=np.float32)
        return out


def bandpass_filter_ecg(sig: np.ndarray, fs: float = 100.0, low: float = 0.5, high: float = 45.0) -> np.ndarray:
    """Clean NaNs and apply zero-phase 4th-order Butterworth bandpass filter per lead."""
    clean = np.nan_to_num(sig.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nyq = 0.5 * fs
    hi = min(high, 0.92 * nyq)
    lo = max(low, 0.1)
    if lo >= hi or clean.shape[0] < 24:
        return clean
    sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, clean, axis=0)
    return np.clip(filtered, -10.0, 10.0).astype(np.float32)


@dataclass
class TrainWaveformNormalizer:
    """Per-lead z-score normalizer fit strictly on Train waveforms."""

    mean_: Optional[np.ndarray] = None
    std_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "TrainWaveformNormalizer":
        # X_train: (N, C, T)
        self.mean_ = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.std_ = np.maximum(X_train.std(axis=(0, 2), keepdims=True), 1e-4).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return ((X - self.mean_) / self.std_).astype(np.float32)


def load_ptbxl_waveforms(
    df: pd.DataFrame, ptb_dir: Path, use_hr: bool = False, limit: int = 0
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Load (N, 12, T) filtered ECG waveforms using wfdb."""
    import wfdb

    col = "filename_hr" if use_hr else "filename_lr"
    fs = 500.0 if use_hr else 100.0
    sub = df.iloc[:limit].copy() if limit and limit > 0 else df
    sigs: List[np.ndarray] = []
    for fname in sub[col].tolist():
        sig, _ = wfdb.rdsamp(str(ptb_dir / fname))
        sig_f = bandpass_filter_ecg(sig, fs=fs)
        sigs.append(sig_f.T)  # (12, T)
    return np.stack(sigs, axis=0).astype(np.float32), sub


def load_mitdb_beats(
    mit_dir: Optional[Path] = None,
    records: Tuple[str, ...] = MITDB_DS1,
    target_len: int = 128,
    max_beats_per_record: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract beat-centered 2-lead windows from MIT-BIH resampled cleanly to target_len."""
    import wfdb

    mdir = Path(mit_dir) if mit_dir is not None else resolve_mitdb_dir()
    cls_to_idx = {c: i for i, c in enumerate(AAMI_CLASSES)}
    win_half = 144  # 288 samples @ 360 Hz = 0.8s centered on R-peak

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    g_list: List[str] = []

    for rec in records:
        sig, _ = wfdb.rdsamp(str(mdir / rec))
        sig = bandpass_filter_ecg(sig[:, :2], fs=360.0)
        ann = wfdb.rdann(str(mdir / rec), "atr")
        count = 0
        for samp, sym in zip(ann.sample, ann.symbol):
            aami = AAMI_SYMBOL_MAP.get(sym)
            if aami is None:
                continue
            if samp - win_half < 0 or samp + win_half > len(sig):
                continue
            seg = sig[samp - win_half : samp + win_half, :]  # (288, 2)
            # Resample 288 -> target_len (128) cleanly
            seg_rs = resample_poly(seg, up=target_len, down=seg.shape[0], axis=0).astype(np.float32)
            X_list.append(seg_rs.T)  # (2, 128)
            y_list.append(cls_to_idx[aami])
            g_list.append(rec)
            count += 1
            if max_beats_per_record and count >= max_beats_per_record:
                break

    return (
        np.stack(X_list, axis=0).astype(np.float32),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(g_list),
    )


def compute_ptbxl_train_eda(df_tr: pd.DataFrame, y_tr: np.ndarray, stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Train-only EDA summary (folds 1-8)."""
    return {
        "cohort_stats": stats,
        "train_rows": int(len(df_tr)),
        "train_patients": int(df_tr["patient_id"].nunique()),
        "train_class_prevalence": {
            c: round(float(y_tr[:, i].mean()), 4) for i, c in enumerate(SUPERCLASSES)
        },
        "train_age_summary": {
            "median": round(float(pd.to_numeric(df_tr["age"], errors="coerce").median()), 2),
            "missing_rate": round(float(pd.to_numeric(df_tr["age"], errors="coerce").isna().mean()), 4),
        },
    }


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
