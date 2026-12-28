"""Automated verification suite for leakage guards, cohort filtering, Track B MIMIC-IV,
and FastAPI Pydantic contract compliance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import ReadmissionPredictorService, app
from eda_and_cleaning import (
    EXPIRED_HOSPICE_DISPOSITION_IDS,
    TrainNumericCleaner,
    clean_base_cohort,
    split_patient_grouped,
)
from features_readmission import (
    MEDICATION_COLS,
    PatientGroupedTargetEncoder,
    build_clinical_features,
)
from mimic_track import build_mimic_allcause_cohort, resolve_mimic_hosp_dir


def _make_synthetic_diabetes_df(n_patients: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    enc_id = 1000
    for pid in range(1, n_patients + 1):
        n_enc = 2 if pid % 3 == 0 else 1
        for k in range(n_enc):
            enc_id += 1
            disp = 11 if (pid == 1 and k == 0) else int(rng.choice([1, 3, 6]))
            row = {
                "encounter_id": enc_id,
                "patient_nbr": pid,
                "race": rng.choice(["Caucasian", "AfricanAmerican", "Asian"]),
                "gender": rng.choice(["Female", "Male"]),
                "age": rng.choice(["[40-50)", "[50-60)", "[70-80)"]),
                "weight": "?",
                "admission_type_id": int(rng.choice([1, 2, 3])),
                "discharge_disposition_id": disp,
                "admission_source_id": int(rng.choice([1, 7])),
                "time_in_hospital": int(rng.integers(1, 14)),
                "payer_code": "MC",
                "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", "?"]),
                "num_lab_procedures": int(rng.integers(10, 80)),
                "num_procedures": int(rng.integers(0, 4)),
                "num_medications": int(rng.integers(2, 25)),
                "number_outpatient": int(rng.integers(0, 3)),
                "number_emergency": int(rng.integers(0, 3)),
                "number_inpatient": int(rng.integers(0, 4)),
                "diag_1": rng.choice(["428", "250.83", "486", "584.9"]),
                "diag_2": "250.00",
                "diag_3": "401.9",
                "number_diagnoses": int(rng.integers(2, 9)),
                "max_glu_serum": rng.choice(["None", ">200", "Norm"]),
                "A1Cresult": rng.choice(["None", ">8", "Norm"]),
                "change": rng.choice(["Ch", "No"]),
                "diabetesMed": "Yes",
                "readmitted": "<30" if (pid % 5 == 0) else rng.choice(["NO", ">30"]),
            }
            for med in MEDICATION_COLS:
                row[med] = rng.choice(["No", "Steady", "Up", "Down"])
            rows.append(row)
    return pd.DataFrame(rows)


def test_expired_hospice_exclusion_and_patient_split() -> None:
    raw = _make_synthetic_diabetes_df(90)
    cleaned, stats = clean_base_cohort(raw, exclude_expired_hospice=True)
    assert stats["excluded_expired_hospice_rows"] == 1
    assert not cleaned["discharge_disposition_id"].isin(EXPIRED_HOSPICE_DISPOSITION_IDS).any()
    assert "weight" not in cleaned.columns
    assert "weight_was_measured" in cleaned.columns
    assert "Not_Measured" in cleaned["A1Cresult"].values

    df_tr, df_va, df_te = split_patient_grouped(cleaned, seed=42)
    p_tr = set(df_tr["patient_nbr"])
    p_va = set(df_va["patient_nbr"])
    p_te = set(df_te["patient_nbr"])
    assert p_tr.isdisjoint(p_va)
    assert p_tr.isdisjoint(p_te)
    assert p_va.isdisjoint(p_te)


def test_strictly_past_history_and_oof_te_leak_guard() -> None:
    raw = _make_synthetic_diabetes_df(60)
    cleaned, _ = clean_base_cohort(raw, exclude_expired_hospice=True)
    cleaner = TrainNumericCleaner().fit(cleaned)
    feat = build_clinical_features(cleaner.transform(cleaned))

    # Patient #3 has 2 encounters; first encounter MUST have prior_encounters == 0
    p3 = feat.loc[feat["patient_nbr"] == 3].sort_values("encounter_id")
    assert len(p3) == 2
    assert p3.iloc[0]["prior_encounters"] == 0.0
    assert p3.iloc[0]["prior_inpatient_sum"] == 0.0
    assert p3.iloc[1]["prior_encounters"] == 1.0
    assert p3.iloc[1]["prior_inpatient_sum"] == float(p3.iloc[0]["number_inpatient"])

    # OOF target encoder must never return degenerate 0/1 memorized values for unique categories
    df_oof = pd.DataFrame(
        {
            "patient_nbr": np.arange(1, 31),
            "medical_specialty": [f"Spec_{i}" for i in range(1, 31)],
            "diag_1_chapter": ["Diabetes"] * 30,
            "diag_1_group3": ["250"] * 30,
            "discharge_disposition_id": [1] * 30,
            "admission_source_id": [7] * 30,
        }
    )
    y = np.array([1 if i % 4 == 0 else 0 for i in range(30)])
    te = PatientGroupedTargetEncoder(n_splits=5).fit_transform(
        df_oof, y, df_oof["patient_nbr"].to_numpy()
    )
    # Unique unseen-in-other-folds categories receive fold prior, never their own 0.0 or 1.0 label
    assert te["medical_specialty_oof_te"].min() > 0.0
    assert te["medical_specialty_oof_te"].max() < 1.0


def test_mimic_demo_track_b_builder() -> None:
    hdir = resolve_mimic_hosp_dir()
    if hdir is None:
        return
    cohort = build_mimic_allcause_cohort(hdir)
    assert len(cohort) > 100
    assert "target_readmit_30d" in cohort.columns
    assert cohort["hospital_expire_flag"].max() == 0


def test_fastapi_predict_contract() -> None:
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    resp = client.post(
        "/predict_readmission",
        json={
            "age": "[70-80)",
            "gender": "Male",
            "admission_type_id": 1,
            "discharge_disposition_id": 3,
            "time_in_hospital": 8,
            "number_emergency": 2,
            "number_inpatient": 2,
            "number_diagnoses": 9,
            "diag_1": "428.0",
            "A1Cresult": ">8",
            "insulin": "Up",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["readmission_probability"] <= 1.0
    assert body["risk_band"] in ("Low", "Medium", "High")
    assert body["condition_category"] == "Cardiac / Circulatory"
    assert body["lace_proxy_score"] >= 10.0
    assert len(body["top_risk_factors"]) >= 2
