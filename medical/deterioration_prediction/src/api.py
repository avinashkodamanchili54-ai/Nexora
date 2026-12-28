"""Clinical Decision-Support FastAPI Service for Patient Deterioration & Early Sepsis Warning.

Never auto-changes appointments, discharges patients, or initiates treatment.
Returns calibrated risk score, risk band, top contributing observations, and alert metadata.
"""

from datetime import datetime, timezone
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(ROOT / "src"))

from features_temporal import engineer_patient_causal

app = FastAPI(title="Patient Deterioration & Early Sepsis Warning API", version="sepsis-stage1-v1")
_bundle = None


class HourlyObservation(BaseModel):
    HR: float | None = None
    O2Sat: float | None = None
    Temp: float | None = None
    SBP: float | None = None
    MAP: float | None = None
    DBP: float | None = None
    Resp: float | None = None
    EtCO2: float | None = None
    Lactate: float | None = None
    WBC: float | None = None
    Creatinine: float | None = None
    Platelets: float | None = None
    Bilirubin_total: float | None = None
    Age: float = 60.0
    Gender: int = 1
    ICULOS: int = 1


class DeteriorationRequest(BaseModel):
    patient_id: str
    hourly_records: list[HourlyObservation] = Field(min_length=1)


class DeteriorationResponse(BaseModel):
    patient_id: str
    risk_score: float
    risk_percent: float
    risk_band: str
    prediction_horizon: str = "6h-12h early sepsis window"
    contributing_observations: list[str]
    risk_trajectory: list[float]
    alert_triggered: bool
    prediction_timestamp: str
    model_version: str = "sepsis-stage1-v1"
    decision_support_notice: str = "Clinical decision support only; requires clinician review."


def get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODELS_DIR / "sepsis_lgbm.pkl")
    return _bundle


def extract_contributing_factors(latest_row: pd.Series) -> list[str]:
    factors = []
    if latest_row.get("HR", 75) > 95 or latest_row.get("HR_diff3", 0) > 10:
        factors.append(f"Elevated/increasing heart rate ({latest_row.get('HR', 0):.0f} bpm)")
    if latest_row.get("O2Sat", 98) < 93 or latest_row.get("O2Sat_diff3", 0) < -3:
        factors.append(f"Low/declining oxygen saturation ({latest_row.get('O2Sat', 0):.1f}%)")
    if latest_row.get("SBP", 120) < 95 or latest_row.get("MAP", 80) < 65:
        factors.append(f"Hypotension / low blood pressure (SBP {latest_row.get('SBP', 0):.0f}, MAP {latest_row.get('MAP', 0):.0f})")
    if latest_row.get("Resp", 16) > 22:
        factors.append(f"Elevated respiratory rate ({latest_row.get('Resp', 0):.0f}/min)")
    if latest_row.get("Shock_Index", 0.6) > 0.9:
        factors.append(f"Elevated Shock Index ({latest_row.get('Shock_Index', 0):.2f})")
    if latest_row.get("Lactate", 1.0) > 2.0:
        factors.append(f"Elevated lactate ({latest_row.get('Lactate', 0):.1f} mmol/L)")
    if not factors:
        factors.append("Routine physiological monitoring within baseline range")
    return factors[:5]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict_risk", response_model=DeteriorationResponse)
def predict_risk(req: DeteriorationRequest):
    b = get_bundle()
    raw_df = pd.DataFrame([obs.model_dump() for obs in req.hourly_records])
    # Ensure all 41 PhysioNet columns exist
    from features_temporal import DEMO_COLS, LAB_COLS, VITAL_COLS
    for col in VITAL_COLS + LAB_COLS + DEMO_COLS:
        if col not in raw_df.columns:
            raw_df[col] = np.nan
    raw_df["SepsisLabel"] = 0

    feat_df = engineer_patient_causal(raw_df, req.patient_id)
    for c in b["feat_cols"]:
        feat_df[c] = feat_df[c].fillna(b["medians"].get(c, 0.0)).astype(np.float32)

    raw_probs = b["lgbm"].predict_proba(feat_df[b["feat_cols"]].to_numpy())[:, 1]
    cal_probs = [round(float(p), 4) for p in b["iso"].predict(raw_probs)]
    latest_prob = cal_probs[-1]
    band = "High" if latest_prob >= max(b["threshold"], 0.25) else ("Medium" if latest_prob >= 0.08 else "Low")

    return DeteriorationResponse(
        patient_id=req.patient_id,
        risk_score=latest_prob,
        risk_percent=round(latest_prob * 100.0, 1),
        risk_band=band,
        contributing_observations=extract_contributing_factors(feat_df.iloc[-1]),
        risk_trajectory=cal_probs,
        alert_triggered=latest_prob >= b["threshold"],
        prediction_timestamp=datetime.now(timezone.utc).isoformat(),
    )
