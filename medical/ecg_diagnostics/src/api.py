"""FastAPI Clinical Decision-Support Endpoint for 12-Lead ECG Superclass Diagnostics."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import lightgbm  # noqa: F401  # Import before PyTorch on macOS to avoid libomp conflict
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from eda_and_cleaning import SUPERCLASSES, bandpass_filter_ecg
from features_ecg import extract_ecg_features
from models_ecg import ECG_CNN_BiGRU_Attn, XResNet1D50_SE


class ECGPredictRequest(BaseModel):
    signal_12xT: List[List[float]] = Field(..., description="12-lead ECG waveform (12 x T)")
    fs: float = Field(100.0, gt=0.0)
    age: Optional[float] = Field(60.0)
    sex: int = Field(0, description="0=Male, 1=Female per PTB-XL coding")
    height: Optional[float] = Field(170.0)
    weight: Optional[float] = Field(72.0)


class ECGPredictResponse(BaseModel):
    probabilities: Dict[str, float]
    predicted_classes: List[str]
    primary_finding: str
    estimated_heart_rate_bpm: float
    prediction_timestamp: str
    clinical_disclaimer: str


class ECGPredictorService:
    def __init__(self, models_dir: Optional[Path] = None) -> None:
        base = models_dir or Path(__file__).resolve().parent.parent / "models"
        self.models_dir = base
        self.loaded = False
        self.bundle = None
        self.res_model = None
        self.gru_model = None
        self._try_load()

    def _try_load(self) -> None:
        prep_path = self.models_dir / "preproc_ptbxl.joblib"
        res_path = self.models_dir / "xresnet1d50_se_ptbxl.pt"
        gru_path = self.models_dir / "cnn_bigru_ptbxl.pt"
        if not (prep_path.exists() and res_path.exists() and gru_path.exists()):
            return
        self.bundle = joblib.load(prep_path)
        meta_dim = int(self.bundle["meta_dim"])

        self.res_model = XResNet1D50_SE(in_channels=12, num_classes=len(SUPERCLASSES), meta_dim=meta_dim)
        self.res_model.load_state_dict(torch.load(res_path, map_location="cpu", weights_only=True)["state_dict"])
        self.res_model.eval()

        self.gru_model = ECG_CNN_BiGRU_Attn(in_channels=12, num_classes=len(SUPERCLASSES), meta_dim=meta_dim)
        self.gru_model.load_state_dict(torch.load(gru_path, map_location="cpu", weights_only=True)["state_dict"])
        self.gru_model.eval()
        self.loaded = True

    def predict(self, req: ECGPredictRequest) -> ECGPredictResponse:
        arr = np.asarray(req.signal_12xT, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 12 or arr.shape[1] < 50:
            raise HTTPException(status_code=422, detail="signal_12xT must have shape (12, T>=50)")

        sig_f = bandpass_filter_ecg(arr.T, fs=req.fs).T[None, :, :]  # (1, 12, T)
        meta_df = pd.DataFrame(
            [
                {
                    "age": req.age,
                    "sex_male": 1.0 if req.sex == 0 else 0.0,
                    "height": req.height,
                    "weight": req.weight,
                    "baseline_drift_flag": 0.0,
                    "static_noise_flag": 0.0,
                    "burst_noise_flag": 0.0,
                    "electrodes_problems_flag": 0.0,
                    "pacemaker_flag": 0.0,
                }
            ]
        )

        if not self.loaded or self.bundle is None:
            feat_df = extract_ecg_features(sig_f, meta_df, fs=req.fs)
            hr = float(feat_df["est_heart_rate_bpm"].iloc[0])
            probs = {c: 0.2 for c in SUPERCLASSES}
            return ECGPredictResponse(
                probabilities=probs,
                predicted_classes=["NORM"],
                primary_finding="NORM (fallback - model not loaded)",
                estimated_heart_rate_bpm=round(hr, 1),
                prediction_timestamp=datetime.now(timezone.utc).isoformat(),
                clinical_disclaimer="Decision support only; requires cardiologist over-read.",
            )

        meta_c = self.bundle["meta_cleaner"].transform(meta_df)
        feat_df = extract_ecg_features(sig_f, meta_c, fs=self.bundle["fs"])
        hr = float(feat_df["est_heart_rate_bpm"].iloc[0])
        x_m = self.bundle["tab_scaler"].transform(feat_df)
        x_w = self.bundle["wave_norm"].transform(sig_f)

        lgb_raw = self.bundle["lgb_ovr"].predict_proba(x_m)
        with torch.no_grad():
            res_raw = torch.sigmoid(self.res_model(torch.from_numpy(x_w), torch.from_numpy(x_m))).numpy()
            gru_raw = torch.sigmoid(self.gru_model(torch.from_numpy(x_w), torch.from_numpy(x_m))).numpy()

        w = self.bundle["ensemble_weights"]
        thrs = self.bundle["thresholds"]
        probs_dict: Dict[str, float] = {}
        pred_cls: List[str] = []

        for c_i, cname in enumerate(SUPERCLASSES):
            p_lgb = float(np.clip(self.bundle["lgb_cals"][c_i].predict([lgb_raw[0, c_i]])[0], 1e-6, 1.0 - 1e-6))
            p_res = float(np.clip(self.bundle["res_cals"][c_i].predict([res_raw[0, c_i]])[0], 1e-6, 1.0 - 1e-6))
            p_gru = float(np.clip(self.bundle["gru_cals"][c_i].predict([gru_raw[0, c_i]])[0], 1e-6, 1.0 - 1e-6))
            p_ens = float(w[0] * p_lgb + w[1] * p_res + w[2] * p_gru)
            probs_dict[cname] = round(p_ens, 4)
            if p_ens >= float(thrs[c_i]):
                pred_cls.append(cname)

        primary = max(probs_dict.items(), key=lambda kv: kv[1])[0]
        if not pred_cls:
            pred_cls = [primary]

        return ECGPredictResponse(
            probabilities=probs_dict,
            predicted_classes=pred_cls,
            primary_finding=primary,
            estimated_heart_rate_bpm=round(hr, 1),
            prediction_timestamp=datetime.now(timezone.utc).isoformat(),
            clinical_disclaimer="Decision support only; requires cardiologist over-read.",
        )


app = FastAPI(title="Nexora 12-Lead ECG Diagnostics API", version="1.0.0")
_service: Optional[ECGPredictorService] = None


def get_service() -> ECGPredictorService:
    global _service
    if _service is None:
        _service = ECGPredictorService()
    return _service


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "models_loaded": get_service().loaded}


@app.post("/predict_ecg", response_model=ECGPredictResponse)
def predict_ecg(payload: ECGPredictRequest) -> ECGPredictResponse:
    return get_service().predict(payload)
