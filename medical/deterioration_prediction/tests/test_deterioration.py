"""Causality, Zero Patient-Overlap, Clinical Utility & API Contract Tests."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features_temporal import DEMO_COLS, LAB_COLS, VITAL_COLS, engineer_patient_causal, get_patient_splits
from evaluate_clinical import physionet_utility_single_patient
import api as api_mod


def _make_stay(hrs: int = 8) -> pd.DataFrame:
    cols = VITAL_COLS + LAB_COLS + DEMO_COLS + ["SepsisLabel"]
    df = pd.DataFrame(np.nan, index=range(hrs), columns=cols)
    df["HR"] = [78, 82, 85, 92, 105, 112, 118, 125][:hrs]
    df["O2Sat"] = [98, 97, 97, 95, 93, 91, 90, 88][:hrs]
    df["SBP"] = [122, 118, 115, 108, 98, 92, 88, 84][:hrs]
    df["MAP"] = [85, 82, 80, 74, 68, 63, 60, 58][:hrs]
    df["Resp"] = [16, 17, 18, 20, 22, 25, 27, 29][:hrs]
    df["Age"] = 64.0
    df["Gender"] = 1
    df["ICULOS"] = np.arange(1, hrs + 1)
    df["SepsisLabel"] = 0
    return df


def test_strict_causality_no_future_leak():
    stay1 = _make_stay(8)
    stay2 = stay1.copy()
    # Mutate future hours t=5,6,7 dramatically
    stay2.loc[5:, "HR"] = 180.0
    stay2.loc[5:, "O2Sat"] = 70.0

    f1 = engineer_patient_causal(stay1, "p_test")
    f2 = engineer_patient_causal(stay2, "p_test")
    # Features at hours 0..4 MUST be 100% identical!
    num_cols = [c for c in f1.columns if c not in ("patient_id", "SepsisLabel")]
    pd.testing.assert_frame_equal(f1.iloc[:5][num_cols], f2.iloc[:5][num_cols])


def test_physionet_utility_score():
    labels = np.array([0] * 10 + [1] * 10)
    _, opt, inac = physionet_utility_single_patient(labels, labels)
    assert opt > inac


def test_patient_splits_disjoint():
    raw_dir = ROOT / "data" / "raw"
    if (raw_dir / "training_setA").exists():
        tr, va, te, _ = get_patient_splits(raw_dir, max_patients_a=100, max_patients_b=20)
        s_tr, s_va, s_te = {p.stem for p in tr}, {p.stem for p in va}, {p.stem for p in te}
        assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)


def test_predict_risk_api(monkeypatch):
    class DummyLGBM:
        def predict_proba(self, X):
            return np.tile([0.2, 0.8], (len(X), 1))

    class DummyIso:
        def predict(self, p):
            return p

    monkeypatch.setattr(
        api_mod,
        "get_bundle",
        lambda: {"lgbm": DummyLGBM(), "iso": DummyIso(), "feat_cols": ["HR", "O2Sat", "SBP", "MAP", "Resp", "Shock_Index"], "medians": {}, "threshold": 0.2},
    )
    client = TestClient(api_mod.app)
    resp = client.post("/predict_risk", json={
        "patient_id": "ICU_101",
        "hourly_records": [{"HR": 115, "O2Sat": 90, "SBP": 88, "MAP": 60, "Resp": 26}],
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk_band"] == "High"
    assert data["alert_triggered"] is True
    assert len(data["contributing_observations"]) >= 1
