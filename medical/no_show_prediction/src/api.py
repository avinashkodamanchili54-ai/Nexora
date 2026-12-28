"""Decision-Support FastAPI Service for Patient Appointment No-Show Prediction.

Strictly follows governance & safety rules:
- Informational risk estimate only; never cancels, blocks, or denies an appointment.
- Returns probability, risk band (Low/Medium/High), model version, timestamp, and suggested outreach.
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

app = FastAPI(title="Patient Appointment No-Show Prediction Service", version="no-show-v1")
_artifacts = None
_model = None


class AppointmentFeaturesIn(BaseModel):
    Age: int = Field(ge=0, le=110)
    Gender: str = Field(default="F")
    Neighbourhood: str = Field(default="UNKNOWN")
    Scholarship: int = Field(default=0, ge=0, le=1)
    Hipertension: int = Field(default=0, ge=0, le=1)
    Diabetes: int = Field(default=0, ge=0, le=1)
    Alcoholism: int = Field(default=0, ge=0, le=1)
    Handcap: int = Field(default=0, ge=0, le=4)
    SMS_received: int = Field(default=0, ge=0, le=1)
    lead_time_days: int = Field(ge=0)
    sched_hour: int = Field(default=10, ge=0, le=23)
    appt_dow: int = Field(default=0, ge=0, le=6)
    appt_month: int = Field(default=1, ge=1, le=12)
    prev_no_show: int = Field(default=0, ge=0)
    earlier_appointments: int = Field(default=0, ge=0)
    days_since_last_appt: int = Field(default=-1, ge=-1)


class NoShowPredictionOut(BaseModel):
    appointment_status: str = "Booked"
    no_show_probability: float
    risk_band: str
    suggested_action: str
    prediction_timestamp: str
    model_version: str = "no-show-v1"
    decision_support_notice: str = "Informational estimate only; appointment remains booked."


def assign_risk_band(prob: float) -> tuple[str, str]:
    if prob >= 0.55:
        return "High", "Prioritized personal confirmation call or additional reminder"
    if prob >= 0.25:
        return "Medium", "Standard reminder and follow-up confirmation request"
    return "Low", "Standard appointment reminder"


def get_model_and_artifacts():
    global _artifacts, _model
    if _model is None:
        _artifacts = joblib.load(MODELS_DIR / "feature_artifacts.pkl")
        _model = joblib.load(MODELS_DIR / "noshow_lgbm.pkl")
    return _model, _artifacts


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=NoShowPredictionOut)
def predict_no_show(req: AppointmentFeaturesIn):
    model, art = get_model_and_artifacts()
    nb_map = art["nb_stats"].set_index("Neighbourhood").to_dict(orient="index")
    nb_hit = nb_map.get(req.Neighbourhood, {})
    prev_perc = (req.prev_no_show / req.earlier_appointments) if req.earlier_appointments > 0 else 0.0

    row = {
        "Age": req.Age,
        "Gender_idx": 1 if req.Gender.upper() == "M" else 0,
        "Scholarship": req.Scholarship,
        "Hipertension": req.Hipertension,
        "Diabetes": req.Diabetes,
        "Alcoholism": req.Alcoholism,
        "Handcap": req.Handcap,
        "SMS_received": req.SMS_received,
        "lead_time_days": req.lead_time_days,
        "is_same_day": 1 if req.lead_time_days == 0 else 0,
        "sched_hour": req.sched_hour,
        "appt_dow": req.appt_dow,
        "appt_month": req.appt_month,
        "is_weekend": 1 if req.appt_dow in (5, 6) else 0,
        "prev_no_show": req.prev_no_show,
        "earlier_appointments": req.earlier_appointments,
        "prev_no_show_perc": prev_perc,
        "days_since_last_appt": req.days_since_last_appt,
        "nb_noshow_rate": nb_hit.get("nb_noshow_rate", art["global_rate"]),
        "nb_count": nb_hit.get("nb_count", 0.0),
        "Neighbourhood_cat": req.Neighbourhood,
    }
    X = pd.DataFrame([row])
    X["Neighbourhood_cat"] = X["Neighbourhood_cat"].astype("category")
    prob = round(float(model.predict_proba(X)[0, 1]), 4)
    band, action = assign_risk_band(prob)
    return NoShowPredictionOut(
        no_show_probability=prob,
        risk_band=band,
        suggested_action=action,
        prediction_timestamp=datetime.now(timezone.utc).isoformat(),
    )
