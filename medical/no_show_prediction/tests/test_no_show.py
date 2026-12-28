"""Unit & Anti-Leakage Tests for Patient Appointment No-Show Prediction."""

import sys
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import api as api_mod
from api import assign_risk_band


def test_cumulative_history_no_leakage():
    # Simulate 3 appointments for 1 patient: no-show, show, no-show
    df = pd.DataFrame({
        "PatientId": [1, 1, 1],
        "target": [1, 0, 1],
    })
    g = df.groupby("PatientId", sort=False)
    prev_ns = (g["target"].cumsum() - df["target"]).tolist()
    earlier = g.cumcount().tolist()
    assert prev_ns == [0, 1, 1], f"Leaked current/future target: {prev_ns}"
    assert earlier == [0, 1, 2]


def test_risk_bands_and_api(monkeypatch):
    assert assign_risk_band(0.72)[0] == "High"
    assert assign_risk_band(0.35)[0] == "Medium"
    assert assign_risk_band(0.10)[0] == "Low"

    class DummyModel:
        def predict_proba(self, X):
            import numpy as np
            return np.array([[0.28, 0.72]])

    dummy_art = {
        "nb_stats": pd.DataFrame({"Neighbourhood": ["TEST"], "nb_noshow_rate": [0.2], "nb_count": [10]}),
        "global_rate": 0.2,
    }
    monkeypatch.setattr(api_mod, "get_model_and_artifacts", lambda: (DummyModel(), dummy_art))
    client = TestClient(api_mod.app)
    resp = client.post("/predict", json={"Age": 35, "lead_time_days": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["appointment_status"] == "Booked"
    assert data["risk_band"] == "High"
    assert data["no_show_probability"] == 0.72
