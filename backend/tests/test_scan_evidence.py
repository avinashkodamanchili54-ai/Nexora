"""Weather, climate and guide texts beside a scan: facts only, about the right disease, and never a new diagnosis."""
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import predict
from app.routers.auth import _get_current_user
from app.services import evidence_service as ev
from app.services.knowledge_service import Hit
from app.services.recommendation_service import recommendation_service

client = TestClient(app)
TODAY = date(2026, 12, 25)
BLB = recommendation_service.get_guidance("bacterial_leaf_blight")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(ev, "_climate", {})
    monkeypatch.setattr(ev, "_weather", {})


def archive(temp=lambda d: 30 if d.year == 2026 else 25, missing=()):
    days = [date(2016, 12, 1) + timedelta(days=n) for n in range((TODAY - date(2016, 12, 1)).days)]
    return {"daily": {"time": [d.isoformat() for d in days],
                      "temperature_2m_mean": [None if d in missing else temp(d) for d in days],
                      "relative_humidity_2m_mean": [80] * len(days), "precipitation_sum": [1.0] * len(days)}}


def books(monkeypatch, *hits):
    asked = {}

    def search(question, crop="", only=(), state=""):
        asked.update(only=set(only), state=state)
        return [h for h in hits if h.collection in only]

    monkeypatch.setattr(ev.knowledge_service, "search", search)
    return asked


def test_recent_days_are_compared_with_the_same_dates_in_earlier_years(monkeypatch):
    monkeypatch.setattr(ev.weather_service, "_fetch_json", lambda *a, **k: archive())
    found = ev.climate(16.3, 80.4, TODAY)
    assert found["years"] == 10 and found["recent"]["temp_c"] == 30 and found["usual"]["temp_c"] == 25
    assert found["recent"]["rain_mm"] == 14


@pytest.mark.parametrize("answer", [None, {}, {"daily": {}}])
def test_missing_climate_is_not_invented_or_remembered(monkeypatch, answer):
    monkeypatch.setattr(ev.weather_service, "_fetch_json", lambda *a, **k: answer)
    assert ev.climate(16.3, 80.4, TODAY) is None and not ev._climate


def test_too_many_missing_days_give_no_average(monkeypatch):
    gone = {TODAY - timedelta(days=n) for n in range(1, 7)}
    monkeypatch.setattr(ev.weather_service, "_fetch_json", lambda *a, **k: archive(missing=gone))
    assert ev.climate(16.3, 80.4, TODAY) is None


def test_a_leap_day_has_a_match_in_other_years():
    assert ev._same_day(date(2028, 2, 29), 2027) == date(2027, 2, 28)


def test_a_farm_without_a_place_is_told_so(monkeypatch):
    monkeypatch.setattr(ev.weather_service, "_fetch_json", lambda *a, **k: pytest.fail("no place, no request"))
    assert ev.weather("India", None, None) == {"available": False, "reason": "location_unknown"}


def test_only_passages_about_this_crop_and_disease_are_shown(monkeypatch):
    books(monkeypatch,
          Hit("guide", "G", "Anthurium", "Bacterial leaf blight: remove and burn the affected leaves of the plant.", 1, 0.9),
          Hit("guide", "G", "Rice", "Sheath blight of rice: drain the field and avoid too much nitrogen.", 2, 0.9),
          Hit("state_guide", "S", "Paddy", "Bacterial leaf blight in paddy: drain the field and avoid too much nitrogen.", 3, 0.9))
    assert [p["source"] for p in ev.knowledge(BLB, "", True)["passages"]] == ["S, page 3"]


def test_false_smut_is_not_shown_for_leaf_smut(monkeypatch):
    books(monkeypatch, Hit("state_guide", "S", "Paddy", "False smut of paddy: avoid late nitrogen and remove smutted balls.", 3, 0.9))
    assert ev.knowledge(recommendation_service.get_guidance("leaf_smut"), "", True)["passages"] == []


def test_pesticides_come_from_the_register_only(monkeypatch):
    books(monkeypatch,
          Hit("state_guide", "S", "Paddy", "Bacterial leaf blight in paddy: drain the field for some days. Spray streptocycline (amount removed). "
              "Spray copper oxychloride.", 3, 0.9),
          Hit("register", "R", "Copper", "Copper X is approved on Rice for Bacterial leaf blight. Dose: 1000 ml", 9, 0.9))
    found = ev.knowledge(BLB, "", True)
    text = found["passages"][0]["text"].lower()
    assert "drain" in text and "strepto" not in text and "copper" not in text and "removed" not in text
    assert found["products"][0]["source"] == "R, page 9"


def test_no_products_for_an_unsure_result(monkeypatch):
    asked = books(monkeypatch, Hit("register", "R", "C", "Copper X is approved on Rice for Bacterial leaf blight.", 9, 0.9))
    assert ev.knowledge(BLB, "Andhra Pradesh", False)["products"] == []
    assert "register" not in asked["only"] and asked["state"] == "Andhra Pradesh"


def test_a_healthy_leaf_gets_no_treatment(monkeypatch):
    monkeypatch.setattr(ev.knowledge_service, "search", lambda *a, **k: pytest.fail("nothing to look up"))
    assert ev.knowledge(recommendation_service.get_guidance("normal"), "", True) == {"passages": [], "products": []}


def test_the_address_needs_a_login():
    assert client.get("/api/predict/evidence?disease_id=blast").status_code == 401


def test_the_farm_of_the_signed_in_farmer_is_used(monkeypatch):
    seen = {}
    monkeypatch.setattr(ev, "weather", lambda *a: seen.update(place=a) or {"available": False, "reason": "x"})
    books(monkeypatch)
    app.dependency_overrides[_get_current_user] = lambda: {
        "user_id": "u", "farm_profile": {"location": "Guntur, Andhra Pradesh", "center_lat": 16.3, "center_lon": 80.4}}
    try:
        body = client.get("/api/predict/evidence?disease_id=blast&sure=true").json()
        missing = client.get("/api/predict/evidence?disease_id=blast").json()["products"]
    finally:
        app.dependency_overrides.pop(_get_current_user, None)
    assert seen["place"] == ("Guntur, Andhra Pradesh", 16.3, 80.4)
    assert set(body) == {"weather", "passages", "products", "acres", "medicine"} and missing == []
    assert "per hectare" in body["medicine"] and body["acres"] is None


@pytest.mark.parametrize("answer, agree", [
    ("Raised orange/rusty powdery pustules on leaf surface", False),
    ("Long gray-green or brown cigar-shaped/water-soaked lesions", True),
    ("Not sure", None),
])
def test_answers_never_overrule_the_photo(monkeypatch, answer, agree):
    import psycopg2

    def no_database(*a, **k):
        raise psycopg2.OperationalError("off")

    monkeypatch.setattr(psycopg2, "connect", no_database)
    result = predict.diagnose_step({
        "top_candidates": [{"disease_id": "b", "disease_name": "Maize Leaf Blight", "confidence": 0.9},
                           {"disease_id": "r", "disease_name": "Maize Common Rust", "confidence": 0.05}],
        "qa_history": [{"answer": answer}, {"answer": "Not sure"}]}, {"name": "T"})
    assert result["decided_disease"]["disease_id"] == "b" and result["answers_agree"] is agree
    assert ("expert" in result["explanation"]) is (agree is False)
