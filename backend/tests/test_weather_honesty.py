"""The app must never show an invented weather value, place, risk or report."""

import json

from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.models.schemas import DiseaseGuidance, ImageQualityReport
from app.routers import weather as weather_router
from app.services import rootcause_service as rootcause_module
from app.services.weather_service import WeatherError, weather_service

from tests.conftest import needs_db

client = TestClient(app)
NUMBERS = ("humidity_percent", "temperature_c", "precipitation_mm", "wind_kmh", "lat", "lon")


def place(name, state, district="", sub="", lat=16.0, code="PPL"):
    return {"name": name, "admin1": state, "admin2": district, "admin3": sub,
            "latitude": lat, "longitude": 80.0, "feature_code": code}


def fake_web(monkeypatch, places=None, forecast=None, archive=None):
    calls = []

    def fetch(url, timeout=5.0):
        calls.append(url)
        if "geocoding" in url:
            return None if places is None else {"results": places}
        return archive if "archive-api" in url else forecast

    monkeypatch.setattr(weather_service, "_fetch_json", fetch)
    return calls


def forecast(**daily):
    base = {"time": [f"2026-12-2{i}" for i in range(5)], "temperature_2m_max": [30.0] * 5,
            "temperature_2m_min": [20.0] * 5, "precipitation_sum": [0.0] * 5,
            "precipitation_probability_max": [5] * 5, "wind_speed_10m_max": [8.0] * 5}
    base.update(daily)
    return {"current": {"temperature_2m": 28.4, "relative_humidity_2m": 81, "precipitation": 0.0,
                        "wind_speed_10m": 6.1},
            "daily": base,
            "hourly": {"time": ["2026-12-20T00:00"], "precipitation": [0.0], "precipitation_probability": [5]}}


def test_service_down_gives_no_numbers(monkeypatch):
    fake_web(monkeypatch)
    body = client.get("/api/weather/alerts?lat=16.3&lon=80.4").json()
    assert body["available"] is False and body["reason"] == "weather_unavailable"
    assert all(body[k] is None for k in NUMBERS) and body["spray_windows"] == []
    week = client.get("/api/weather/forecasting?lat=16.3&lon=80.4").json()
    assert week["available"] is False and week["weekly_forecast"] == [] and "recent" not in week


@pytest.mark.parametrize("query", ["", "?location=", "?location=India", "?location=Nowhere", "?lat=16.3"])
def test_unknown_place_is_not_replaced(monkeypatch, query):
    calls = fake_web(monkeypatch, places=[], forecast=forecast())
    for path in ("alerts", "forecasting"):
        body = client.get(f"/api/weather/{path}{query}").json()
        assert body["available"] is False and body["reason"] == "location_unknown"
        assert "Guntur" not in json.dumps(body)
    assert not any("/v1/forecast" in c for c in calls)


def test_place_search_uses_state_and_rejects_lookalikes(monkeypatch):
    calls = fake_web(monkeypatch, places=[place("Guntur", "Andhra Pradesh", lat=16.3), place("Guntūr", "Telangana", lat=17.6)])
    assert weather_service._geocode("Guntur, Telangana").lat == 17.6
    assert "countryCode=IN" in calls[0]
    with pytest.raises(WeatherError):
        weather_service._geocode("Guntur, Kerala")
    fake_web(monkeypatch, places=[place("Punjābpura", "Uttar Pradesh")])
    with pytest.raises(WeatherError):
        weather_service._geocode("Punjab")
    fake_web(monkeypatch, places=[place("Thenali", "Andhra Pradesh", "Guntūr District", "Tenali")])
    assert weather_service._geocode("Tenali, Guntur").label == "Thenali, Andhra Pradesh"


def test_live_values_are_passed_through_without_risk_claims(monkeypatch):
    fake_web(monkeypatch, forecast=forecast())
    body = client.get("/api/weather/alerts?lat=16.3&lon=80.4&location=My%20farm").json()
    assert (body["temperature_c"], body["humidity_percent"], body["wind_kmh"]) == (28.4, 81, 6.1)
    assert "threat_radar" not in body and "risk_level" not in body


def test_missing_forecast_value_is_never_safe(monkeypatch):
    fake_web(monkeypatch, forecast=forecast(precipitation_sum=[None, 0.0, 5.0, 0.0, 0.0],
                                            wind_speed_10m_max=[8.0, None, None, 15.0, 8.0]))
    days = client.get("/api/weather/alerts?lat=16.3&lon=80.4").json()["spray_windows"]
    assert [d["status"] for d in days] == ["Unknown", "Unknown", "Avoid", "Caution", "Safe"]
    assert days[0]["rain_mm"] is None


def test_missing_history_is_not_filled_in(monkeypatch):
    fake_web(monkeypatch, forecast=forecast())
    body = client.get("/api/weather/forecasting?lat=16.3&lon=80.4").json()
    assert body["available"] is True and body["recent"]["week_total_rain_mm"] == 0.0
    assert all(body["recent"][k] is None for k in ("avg_max_temp_c", "total_rain_mm", "temp_change_c"))


def test_no_sample_outbreaks(_rolled_back_database):
    """A fabricated report is never shown as a real one, even if a row for it exists."""
    run = _rolled_back_database
    if run is None:
        pytest.skip("no database reachable")
    run("""INSERT INTO public.outbreaks (signal_id, location, crop, symptom_summary, severity)
           VALUES ('demo-01', 'X', 'Y', 'Z', 'High') ON CONFLICT (signal_id) DO NOTHING""")
    shown = client.get("/api/weather/outbreaks").json()
    assert all(o["signal_id"] != "demo-01" for o in shown)


@pytest.mark.parametrize("humidity", [None, 82])
def test_humidity_is_evidence_only_when_measured(monkeypatch, humidity):
    monkeypatch.setattr(rootcause_module.llm_service, "_generate_content", lambda *a, **k: None)
    guidance = DiseaseGuidance(disease_id="blast", name="Blast", severity="High", symptoms=[], causes=[],
                               treatments=[], preventions=[])
    quality = ImageQualityReport(quality_score=90, is_blurry=False, is_dark=False, is_usable=True,
                                 warnings=[], resolution="224x224")
    result = rootcause_module.rootcause_service.investigate(
        guidance=guidance, confidence=0.8, image_quality=quality, humidity_percent=humidity)
    text = result.hypotheses[0].model_dump_json().lower()
    assert ("humidity" in text) is (humidity is not None)


@needs_db
def test_farmer_without_location_is_not_placed_in_guntur(signed_in):
    body = client.post("/api/farmers/register", json={"name": "Test", "phone": "0000000000"}).json()
    assert (body["location"], body["center_lat"], body["center_lon"]) == ("", None, None)
