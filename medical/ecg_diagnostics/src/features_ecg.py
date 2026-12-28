"""Hybrid clinical, spectral, HRV, and lead-energy feature engineering for 12-lead ECGs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler

META_FEATURE_COLS = (
    "age",
    "sex_male",
    "bmi_est",
    "age_x_sex",
    "age_missing",
    "height_missing",
    "weight_missing",
    "baseline_drift_flag",
    "static_noise_flag",
    "burst_noise_flag",
    "electrodes_problems_flag",
    "pacemaker_flag",
)

LEAD_NAMES = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


def _extract_hrv_row(lead_ii: np.ndarray, fs: float) -> tuple[float, float, float, float]:
    sig = lead_ii - np.median(lead_ii)
    thr = max(float(np.std(sig)) * 1.25, 0.05)
    min_dist = max(int(0.30 * fs), 5)  # max ~200 bpm
    peaks, _ = find_peaks(np.abs(sig), height=thr, distance=min_dist)
    if len(peaks) < 2:
        return 75.0, 800.0, 0.0, 0.0
    rr_ms = np.diff(peaks) * (1000.0 / fs)
    rr_ms = rr_ms[(rr_ms >= 250.0) & (rr_ms <= 2200.0)]
    if len(rr_ms) == 0:
        return 75.0, 800.0, 0.0, 0.0
    mean_rr = float(np.mean(rr_ms))
    hr = float(np.clip(60000.0 / max(mean_rr, 250.0), 30.0, 220.0))
    sdnn = float(np.std(rr_ms)) if len(rr_ms) > 1 else 0.0
    rmssd = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2))) if len(rr_ms) > 1 else 0.0
    return hr, mean_rr, sdnn, rmssd


def extract_ecg_features(
    X_wave: np.ndarray, df_meta: pd.DataFrame, fs: float = 100.0
) -> pd.DataFrame:
    """Compute vectorized time-domain, FFT spectral, HRV, lead-ratio, and demographic features.

    Args:
        X_wave: (N, 12, T) bandpass-filtered waveforms.
        df_meta: Clean metadata DataFrame aligned with X_wave.
        fs: Sampling frequency in Hz (100.0 or 500.0).
    """
    n, c, t = X_wave.shape
    feats: Dict[str, np.ndarray] = {}

    # 1. Per-lead time-domain statistics (vectorized over N, C)
    rms = np.sqrt(np.mean(X_wave ** 2, axis=2))
    std = np.std(X_wave, axis=2)
    ptp = np.ptp(X_wave, axis=2)
    q05 = np.percentile(X_wave, 5, axis=2)
    q95 = np.percentile(X_wave, 95, axis=2)
    sk = np.nan_to_num(skew(X_wave, axis=2, nan_policy="omit"), nan=0.0)
    ku = np.nan_to_num(kurtosis(X_wave, axis=2, nan_policy="omit"), nan=0.0)

    # 2. Vectorized FFT spectral bandpowers (0.5-5 Hz, 5-20 Hz, 20-45 Hz)
    freqs = np.fft.rfftfreq(t, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(X_wave, axis=2)) ** 2
    total_pow = np.maximum(psd.sum(axis=2), 1e-8)

    b1 = (freqs >= 0.5) & (freqs < 5.0)
    b2 = (freqs >= 5.0) & (freqs < 20.0)
    b3 = (freqs >= 20.0) & (freqs <= min(45.0, 0.49 * fs))
    p_low = psd[:, :, b1].sum(axis=2) / total_pow
    p_qrs = psd[:, :, b2].sum(axis=2) / total_pow
    p_hi = psd[:, :, b3].sum(axis=2) / total_pow

    for i in range(c):
        lname = LEAD_NAMES[i] if i < len(LEAD_NAMES) else f"L{i}"
        feats[f"{lname}_rms"] = rms[:, i].astype(np.float32)
        feats[f"{lname}_std"] = std[:, i].astype(np.float32)
        feats[f"{lname}_ptp"] = ptp[:, i].astype(np.float32)
        feats[f"{lname}_q05"] = q05[:, i].astype(np.float32)
        feats[f"{lname}_q95"] = q95[:, i].astype(np.float32)
        feats[f"{lname}_skew"] = sk[:, i].astype(np.float32)
        feats[f"{lname}_kurt"] = ku[:, i].astype(np.float32)
        feats[f"{lname}_p_low"] = p_low[:, i].astype(np.float32)
        feats[f"{lname}_p_qrs"] = p_qrs[:, i].astype(np.float32)
        feats[f"{lname}_p_hi"] = p_hi[:, i].astype(np.float32)

    # 3. Clinical lead-region energy ratios (Inferior: II, III, AVF vs Anterior: V1-V4; Lateral: I, AVL, V5, V6)
    if c >= 12:
        inf_e = rms[:, [1, 2, 5]].mean(axis=1)
        ant_e = rms[:, [6, 7, 8, 9]].mean(axis=1)
        lat_e = rms[:, [0, 4, 10, 11]].mean(axis=1)
        sep_e = rms[:, [6, 7]].mean(axis=1)
        feats["inferior_to_anterior_rms"] = (inf_e / np.maximum(ant_e, 1e-4)).astype(np.float32)
        feats["lateral_to_septal_rms"] = (lat_e / np.maximum(sep_e, 1e-4)).astype(np.float32)
        feats["global_rms_mean"] = rms.mean(axis=1).astype(np.float32)
        feats["global_qrs_power_mean"] = p_qrs.mean(axis=1).astype(np.float32)

    # 4. HRV features on Lead II (index 1 if available else 0)
    lead_idx = 1 if c > 1 else 0
    hr_arr = np.zeros(n, dtype=np.float32)
    rr_arr = np.zeros(n, dtype=np.float32)
    sdnn_arr = np.zeros(n, dtype=np.float32)
    rmssd_arr = np.zeros(n, dtype=np.float32)
    for row_i in range(n):
        hr, mr, sd, rm = _extract_hrv_row(X_wave[row_i, lead_idx], fs=fs)
        hr_arr[row_i] = hr
        rr_arr[row_i] = mr
        sdnn_arr[row_i] = sd
        rmssd_arr[row_i] = rm

    feats["est_heart_rate_bpm"] = hr_arr
    feats["rr_mean_ms"] = rr_arr
    feats["rr_sdnn_ms"] = sdnn_arr
    feats["rr_rmssd_ms"] = rmssd_arr

    # 5. Clean demographic & signal quality metadata
    for col in META_FEATURE_COLS:
        if col in df_meta.columns:
            feats[col] = pd.to_numeric(df_meta[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

    return pd.DataFrame(feats, index=df_meta.index)


@dataclass
class TrainTabularScaler:
    """Fits StandardScaler & median imputer strictly on Train engineered features."""

    scaler: StandardScaler = field(default_factory=StandardScaler)
    medians_: Dict[str, float] = field(default_factory=dict)
    cols_: List[str] = field(default_factory=list)

    def fit(self, df_train: pd.DataFrame) -> "TrainTabularScaler":
        self.cols_ = list(df_train.columns)
        work = df_train.copy()
        for c in self.cols_:
            med = float(work[c].median()) if work[c].notna().any() else 0.0
            self.medians_[c] = med
            work[c] = work[c].fillna(med)
        self.scaler.fit(work.to_numpy(dtype=np.float32))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        work = df[self.cols_].copy()
        for c in self.cols_:
            work[c] = work[c].fillna(self.medians_[c])
        return self.scaler.transform(work.to_numpy(dtype=np.float32)).astype(np.float32)
