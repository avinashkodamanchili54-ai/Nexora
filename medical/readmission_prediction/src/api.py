"""FastAPI Clinical Decision-Support Endpoint for 30-Day Hospital Readmission Risk."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
# Import GBDT C++ runtimes before PyTorch to avoid macOS libomp initialization conflicts
import catboost  # noqa: F401
import joblib
import lightgbm  # noqa: F401
import numpy as np
import pandas as pd
import xgboost  # noqa: F401
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from eda_and_cleaning import age_subgroup, parse_age_midpoint
from features_readmission import MEDICATION_COLS, build_clinical_features
from train_pytorch_readmission import TabularResNetReadmit

CONDITION_DISPLAY = {
    "Circulatory": "Cardiac / Circulatory",
    "Diabetes": "Diabetes / Endocrine",
    "Endocrine_Metabolic": "Diabetes / Endocrine",
    "Respiratory": "Respiratory",
    "Renal_Genitourinary": "Renal / Genitourinary",
    "Digestive": "Gastrointestinal / Digestive",
    "Neoplasms": "Oncology / Neoplasms",
    "Injury_Poisoning": "Injury / Trauma",
    "Infectious": "Infectious Disease",
}


class ReadmissionRequest(BaseModel):
    age: str = Field("[70-80)", description="Age bracket e.g. '[70-80)' or numeric string")
    gender: str = Field("Female")
    race: str = Field("Caucasian")
    admission_type_id: int = Field(1, description="1=Emergency, 2=Urgent, 3=Elective")
    discharge_disposition_id: int = Field(1, description="1=Home, 3=SNF, 6=Home Health")
    admission_source_id: int = Field(7, description="7=Emergency Room, 1=Physician Referral")
    time_in_hospital: int = Field(5, ge=1, le=60)
    num_lab_procedures: int = Field(45, ge=0)
    num_procedures: int = Field(1, ge=0)
    num_medications: int = Field(14, ge=0)
    number_outpatient: int = Field(0, ge=0)
    number_emergency: int = Field(1, ge=0)
    number_inpatient: int = Field(1, ge=0)
    number_diagnoses: int = Field(7, ge=1)
    diag_1: str = Field("428", description="Primary ICD-9 diagnosis code")
    diag_2: str = Field("250.00", description="Secondary ICD-9 diagnosis code")
    diag_3: str = Field("401.9", description="Tertiary ICD-9 diagnosis code")
    medical_specialty: str = Field("InternalMedicine")
    payer_code: str = Field("MC")
    max_glu_serum: str = Field("Not_Measured")
    A1Cresult: str = Field(">8")
    insulin: str = Field("Up")
    change: str = Field("Ch")
    diabetesMed: str = Field("Yes")
    weight_was_measured: int = Field(0, ge=0, le=1)
    medications_override: Optional[Dict[str, str]] = Field(default=None)


class RiskFactorItem(BaseModel):
    factor: str
    impact: float
    detail: str


class ReadmissionResponse(BaseModel):
    readmission_probability: float
    readmission_probability_pct: float
    risk_band: str
    condition_category: str
    lace_proxy_score: float
    follow_up_priority: str
    top_risk_factors: List[RiskFactorItem]
    prediction_timestamp: str
    clinical_disclaimer: str


class ReadmissionPredictorService:
    """Loads calibrated ensemble artifacts and serves deterministic readmission risk."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        base = models_dir or Path(__file__).resolve().parent.parent / "models"
        self.models_dir = base
        self.loaded = False
        self.cleaner = None
        self.prep = None
        self.lgb_model = None
        self.cat_model = None
        self.xgb_model = None
        self.cals = None
        self.nn_model = None
        self.cal_nn = None
        self.cal_ens = None
        self.weights = {"LightGBM": 1.0, "CatBoost": 0.0, "XGBoost": 0.0, "PyTorch_TabularResNet": 0.0}
        self._try_load()

    def _try_load(self) -> None:
        prep_path = self.models_dir / "preprocessor.joblib"
        lgb_path = self.models_dir / "lgb_model.joblib"
        if not (prep_path.exists() and lgb_path.exists()):
            return

        bundle = joblib.load(prep_path)
        self.cleaner = bundle["cleaner"]
        self.prep = bundle["preprocessor"]
        self.lgb_model = joblib.load(lgb_path)
        self.cat_model = joblib.load(self.models_dir / "cat_model.joblib") if (self.models_dir / "cat_model.joblib").exists() else None
        self.xgb_model = joblib.load(self.models_dir / "xgb_model.joblib") if (self.models_dir / "xgb_model.joblib").exists() else None
        self.cals = joblib.load(self.models_dir / "calibrators_gbdt.joblib") if (self.models_dir / "calibrators_gbdt.joblib").exists() else None

        nn_path = self.models_dir / "tabular_resnet_readmit.pt"
        if nn_path.exists():
            ckpt = torch.load(nn_path, map_location="cpu", weights_only=True)
            self.nn_model = TabularResNetReadmit(
                num_features=ckpt["num_features"],
                cat_cardinalities=ckpt["cat_cardinalities"],
                hidden_dim=ckpt["hidden_dim"],
                num_blocks=ckpt["num_blocks"],
                dropout=ckpt["dropout"],
            )
            self.nn_model.load_state_dict(ckpt["state_dict"])
            self.nn_model.eval()
            cal_nn_path = self.models_dir / "calibrator_nn.joblib"
            self.cal_nn = joblib.load(cal_nn_path) if cal_nn_path.exists() else None

        cal_ens_path = self.models_dir / "calibrator_ensemble.joblib"
        if cal_ens_path.exists():
            self.cal_ens = joblib.load(cal_ens_path)

        ens_cfg = self.models_dir / "ensemble_config.json"
        if ens_cfg.exists():
            with open(ens_cfg) as f:
                self.weights = json.load(f)

        self.loaded = True

    def _build_single_row(self, req: ReadmissionRequest) -> pd.DataFrame:
        row: Dict[str, Any] = {
            "encounter_id": 999999999,
            "patient_nbr": 999999999,
            "race": req.race,
            "gender": req.gender,
            "age": req.age,
            "admission_type_id": req.admission_type_id,
            "discharge_disposition_id": req.discharge_disposition_id,
            "admission_source_id": req.admission_source_id,
            "time_in_hospital": req.time_in_hospital,
            "payer_code": req.payer_code,
            "medical_specialty": req.medical_specialty,
            "num_lab_procedures": req.num_lab_procedures,
            "num_procedures": req.num_procedures,
            "num_medications": req.num_medications,
            "number_outpatient": req.number_outpatient,
            "number_emergency": req.number_emergency,
            "number_inpatient": req.number_inpatient,
            "diag_1": req.diag_1,
            "diag_2": req.diag_2,
            "diag_3": req.diag_3,
            "number_diagnoses": req.number_diagnoses,
            "max_glu_serum": req.max_glu_serum,
            "A1Cresult": req.A1Cresult,
            "insulin": req.insulin,
            "change": req.change,
            "diabetesMed": req.diabetesMed,
            "weight_was_measured": req.weight_was_measured,
        }
        for med in MEDICATION_COLS:
            if med not in row:
                row[med] = "No"
        if req.medications_override:
            for k, v in req.medications_override.items():
                if k in row:
                    row[k] = v

        df = pd.DataFrame([row])
        age_mid = parse_age_midpoint(req.age)
        if np.isnan(age_mid):
            try:
                age_mid = float(req.age)
            except ValueError:
                age_mid = 65.0
        df["age_midpoint"] = age_mid
        df["age_group_eval"] = age_subgroup(age_mid)
        return df

    def predict(self, req: ReadmissionRequest) -> ReadmissionResponse:
        df = self._build_single_row(req)
        if self.cleaner is not None:
            df = self.cleaner.transform(df)
        feat_df = build_clinical_features(df)

        lace_score = float(feat_df["lace_proxy_score"].iloc[0])
        diag1_chapter = str(feat_df["diag_1_chapter"].iloc[0])
        condition_category = CONDITION_DISPLAY.get(diag1_chapter, diag1_chapter.replace("_", " "))

        top_factors: List[RiskFactorItem] = []

        if self.loaded and self.prep is not None and self.lgb_model is not None:
            X_gbdt, cat_cols = self.prep.transform_for_gbdt(feat_df, is_train=False)
            lgb_raw = float(self.lgb_model.predict_proba(X_gbdt)[:, 1][0])
            p_lgb = float(np.clip(self.cals["lgb"].predict([lgb_raw])[0], 1e-6, 1.0 - 1e-6)) if self.cals else lgb_raw

            probs_vec = [p_lgb]
            w_vec = [float(self.weights.get("LightGBM", 1.0))]

            if self.cat_model is not None and self.cals is not None:
                X_cb = X_gbdt.copy()
                for c in cat_cols:
                    X_cb[c] = X_cb[c].astype(str)
                cb_raw = float(self.cat_model.predict_proba(X_cb)[:, 1][0])
                p_cb = float(np.clip(self.cals["cat"].predict([cb_raw])[0], 1e-6, 1.0 - 1e-6))
                probs_vec.append(p_cb)
                w_vec.append(float(self.weights.get("CatBoost", 0.0)))

            if self.xgb_model is not None and self.cals is not None:
                xgb_raw = float(self.xgb_model.predict_proba(X_gbdt)[:, 1][0])
                p_xgb = float(np.clip(self.cals["xgb"].predict([xgb_raw])[0], 1e-6, 1.0 - 1e-6))
                probs_vec.append(p_xgb)
                w_vec.append(float(self.weights.get("XGBoost", 0.0)))

            if self.nn_model is not None:
                x_num, x_cat, _ = self.prep.transform_for_pytorch(feat_df, is_train=False)
                with torch.no_grad():
                    logit = self.nn_model(torch.from_numpy(x_num), torch.from_numpy(x_cat))
                    nn_raw = float(torch.sigmoid(logit).item())
                p_nn = float(np.clip(self.cal_nn.predict([nn_raw])[0], 1e-6, 1.0 - 1e-6)) if self.cal_nn else nn_raw
                probs_vec.append(p_nn)
                w_vec.append(float(self.weights.get("PyTorch_TabularResNet", 0.0)))

            w_arr = np.asarray(w_vec, dtype=np.float64)
            w_arr = w_arr / max(float(w_arr.sum()), 1e-8)
            raw_blend = float(np.dot(w_arr, np.asarray(probs_vec, dtype=np.float64)))
            prob = float(np.clip(self.cal_ens.predict([raw_blend])[0], 1e-6, 1.0 - 1e-6)) if self.cal_ens is not None else raw_blend

            # Local SHAP/TreeSHAP contributions from LightGBM
            contribs = self.lgb_model.predict_proba(X_gbdt, pred_contrib=True)
            if isinstance(contribs, list):
                contrib_row = contribs[1][0][:-1]
            else:
                contrib_row = contribs[0][:-1]
            feat_names = list(X_gbdt.columns)
            top_idx = np.argsort(np.abs(contrib_row))[::-1][:5]
            for idx in top_idx:
                fname = feat_names[int(idx)]
                val = X_gbdt.iloc[0, int(idx)]
                top_factors.append(
                    RiskFactorItem(
                        factor=fname,
                        impact=round(float(contrib_row[int(idx)]), 4),
                        detail=f"{fname}={val}",
                    )
                )
        else:
            # Clinical LACE fallback heuristic when serialized checkpoints are absent
            prob = float(np.clip(0.04 + 0.015 * lace_score + 0.025 * min(req.number_inpatient, 5), 0.02, 0.85))
            top_factors = [
                RiskFactorItem(factor="lace_proxy_score", impact=round(lace_score * 0.05, 4), detail=f"LACE proxy={lace_score}"),
                RiskFactorItem(factor="number_inpatient", impact=round(req.number_inpatient * 0.04, 4), detail=f"Prior inpatient visits={req.number_inpatient}"),
            ]

        pct = round(prob * 100.0, 2)
        if pct >= 25.0:
            band = "High"
            priority = "Urgent (24-48h transitional care call + 7-day specialist review)"
        elif pct >= 12.0:
            band = "Medium"
            priority = "Elevated (Telehealth check-in within 72h + medication reconciliation)"
        else:
            band = "Low"
            priority = "Routine discharge follow-up"

        return ReadmissionResponse(
            readmission_probability=round(prob, 4),
            readmission_probability_pct=pct,
            risk_band=band,
            condition_category=condition_category,
            lace_proxy_score=lace_score,
            follow_up_priority=priority,
            top_risk_factors=top_factors,
            prediction_timestamp=datetime.now(timezone.utc).isoformat(),
            clinical_disclaimer="Decision support only; review clinically before altering discharge plans.",
        )


app = FastAPI(title="Nexora 30-Day Readmission Risk Service", version="1.0.0")
_service: Optional[ReadmissionPredictorService] = None


def get_service() -> ReadmissionPredictorService:
    global _service
    if _service is None:
        _service = ReadmissionPredictorService()
    return _service


@app.get("/health")
def health() -> Dict[str, Any]:
    svc = get_service()
    return {"status": "ok", "models_loaded": svc.loaded}


@app.post("/predict_readmission", response_model=ReadmissionResponse)
def predict_readmission(payload: ReadmissionRequest) -> ReadmissionResponse:
    return get_service().predict(payload)
