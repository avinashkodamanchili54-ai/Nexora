"""Automated tests for ECG pipeline leakage guards, model shapes, MIT-BIH split, and FastAPI."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import app
from eda_and_cleaning import (
    MITDB_DS1,
    MITDB_DS2,
    SUPERCLASSES,
    TrainMetadataCleaner,
    TrainWaveformNormalizer,
    bandpass_filter_ecg,
    load_ptbxl_metadata,
    resolve_ptbxl_dir,
    split_ptbxl_official,
)
from features_ecg import extract_ecg_features
from models_ecg import BeatTransferNet, ECG_CNN_BiGRU_Attn, XResNet1D50_SE


def test_ptbxl_official_split_patient_disjoint() -> None:
    try:
        ptb_dir = resolve_ptbxl_dir()
    except FileNotFoundError:
        return
    df, y_mat, stats = load_ptbxl_metadata(ptb_dir)
    assert stats["diagnostic_records"] > 20000
    (df_tr, y_tr), (df_va, y_va), (df_te, y_te) = split_ptbxl_official(df, y_mat)
    p_tr = set(df_tr["patient_id"])
    p_va = set(df_va["patient_id"])
    p_te = set(df_te["patient_id"])
    assert p_tr.isdisjoint(p_va)
    assert p_tr.isdisjoint(p_te)
    assert p_va.isdisjoint(p_te)
    assert y_tr.shape[1] == len(SUPERCLASSES)


def test_mitdb_interpatient_disjoint() -> None:
    assert set(MITDB_DS1).isdisjoint(set(MITDB_DS2))
    assert len(MITDB_DS1) == 22 and len(MITDB_DS2) == 22


def test_waveform_cleaner_features_and_models() -> None:
    rng = np.random.default_rng(42)
    X_raw = rng.normal(0.0, 0.5, size=(6, 12, 1000)).astype(np.float32)
    X_filt = np.stack([bandpass_filter_ecg(x.T, fs=100.0).T for x in X_raw], axis=0)
    norm = TrainWaveformNormalizer().fit(X_filt[:4])
    X_n = norm.transform(X_filt)
    assert X_n.shape == (6, 12, 1000)

    df_meta = pd.DataFrame(
        {
            "age": [55.0, np.nan, 72.0, 61.0, 48.0, 67.0],
            "height": [170.0, 165.0, np.nan, 175.0, 168.0, 172.0],
            "weight": [70.0, 68.0, 80.0, np.nan, 62.0, 75.0],
            "sex_male": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            "baseline_drift_flag": [0.0] * 6,
            "static_noise_flag": [0.0] * 6,
            "burst_noise_flag": [0.0] * 6,
            "electrodes_problems_flag": [0.0] * 6,
            "pacemaker_flag": [0.0] * 6,
        }
    )
    cleaner = TrainMetadataCleaner().fit(df_meta.iloc[:4])
    df_c = cleaner.transform(df_meta)
    assert not df_c[["age", "height", "weight", "bmi_est"]].isna().any().any()

    feats = extract_ecg_features(X_filt, df_c, fs=100.0)
    meta_dim = feats.shape[1]
    xm = torch.randn(4, meta_dim)
    xw = torch.from_numpy(X_n[:4])

    m1 = XResNet1D50_SE(in_channels=12, num_classes=5, meta_dim=meta_dim)
    m2 = ECG_CNN_BiGRU_Attn(in_channels=12, num_classes=5, meta_dim=meta_dim)
    assert m1(xw, xm).shape == (4, 5)
    assert m2(xw, xm).shape == (4, 5)

    bt = BeatTransferNet(num_classes=5)
    assert bt(torch.randn(4, 2, 128)).shape == (4, 5)


def test_fastapi_predict_ecg_contract() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    sig = np.random.default_rng(7).normal(0.0, 0.4, size=(12, 500)).tolist()
    resp = client.post("/predict_ecg", json={"signal_12xT": sig, "fs": 100.0, "age": 64.0, "sex": 0})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["probabilities"].keys()) == set(SUPERCLASSES)
    assert len(body["predicted_classes"]) >= 1
