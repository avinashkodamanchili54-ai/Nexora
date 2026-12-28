"""FastAPI /extract Contract Test (with mocked pipeline if checkpoint not yet trained)."""

import sys
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import api.main as api_main
from inference import ClinicalDocumentResult, ConditionOut, MedicationOut


class DummyPipeline:
    def extract(self, text: str, confidence_threshold: float = 0.80) -> ClinicalDocumentResult:
        return ClinicalDocumentResult(
            model_used="dummy_test",
            conditions=[
                ConditionOut(
                    name="diabetes", label="DISEASE", status="absent", confidence=0.95,
                    section="general", start_char=18, end_char=26, evidence_text=text,
                )
            ],
            symptoms=[],
            medications=[
                MedicationOut(
                    name="Glycomet", dosage="500 mg", frequency="BD", status="present",
                    confidence=0.92, start_char=34, end_char=42,
                    normalized_salt="Metformin (500mg)", d3_brand_count=50,
                )
            ],
            review_required=False,
            review_reasons=[],
        )


def test_health_and_extract(monkeypatch):
    monkeypatch.setattr(api_main, "get_pipeline", lambda: DummyPipeline())
    client = TestClient(api_main.app)
    assert client.get("/health").status_code == 200
    resp = client.post("/extract", json={"text": "No history of diabetes, takes Glycomet 500 mg BD."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["conditions"][0]["status"] == "absent"
    assert data["medications"][0]["normalized_salt"] == "Metformin (500mg)"
