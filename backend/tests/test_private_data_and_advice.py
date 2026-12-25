"""Problems found in the review of 25 December 2026: open private data, secrets in code, and crashes."""
import json
import os
import re
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR
from app.main import app
from app.models.schemas import SprayWindowDay, WeatherAlert
from app.routers import alerts, auth, farmers, history
from app.services import auth_service
from app.services.recommendation_service import DISEASE_DB, recommendation_service

client = TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("method, path", [
    ("GET", "/api/history"), ("DELETE", "/api/history"), ("PATCH", "/api/history/x/verify"),
    ("GET", "/api/farmers"), ("GET", "/api/farmers/x"), ("POST", "/api/farmers/register"),
    ("POST", "/api/predict"), ("POST", "/api/predict/diagnose-step"), ("GET", "/api/predict/reports"),
])
def test_private_routes_need_a_login(method, path):
    body = {} if method in ("POST", "PATCH") else None
    assert client.request(method, path, json=body).status_code == 401
    assert client.request(method, path, json=body, headers={"Authorization": "Bearer made-up"}).status_code == 401


def test_the_old_public_key_cannot_make_a_login():
    from jose import jwt
    forged = jwt.encode({"user_id": "x", "phone": "9876543210"}, "nexora-dev-secret-change-in-prod-2026", algorithm="HS256")
    assert auth_service.decode_token(forged) is None
    assert auth_service.decode_token(auth_service.create_access_token({"user_id": "x"}))["user_id"] == "x"


def test_a_missing_login_key_is_random_each_time():
    def key():
        code = "from app.services import auth_service as a; print(a.SECRET_KEY)"
        return subprocess.run([sys.executable, "-c", code], cwd=BASE_DIR, capture_output=True, text=True,
                              env={**os.environ, "JWT_SECRET": ""}).stdout.strip()
    first, second = key(), key()
    assert len(first) == 64 and first != second


def test_no_password_or_key_is_written_in_the_code():
    for path in (BASE_DIR / "app").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"postgres(ql)?://[^:\s\"']+:[^@\s\"']+@|sb_(publishable|secret)_\w{8}|nexora-dev-secret", text), path.name


def _scan(scan_id, user_id=None):
    entry = dict(scan_id=scan_id, timestamp="t", filename="f", crop_mode="paddy", disease_id="blast", disease_name="Blast",
                 confidence=0.9, severity="High", language="en")
    return {**entry, "user_id": user_id} if user_id else entry


def test_a_farmer_sees_and_clears_only_their_own_scans(signed_in):
    history.HISTORY_FILE.write_text(json.dumps([_scan("mine", "farmer-1"), _scan("theirs", "farmer-2"), _scan("old")]))
    assert [s["scan_id"] for s in client.get("/api/history").json()] == ["mine"]
    assert client.delete("/api/history").status_code == 200
    assert [s["scan_id"] for s in json.loads(history.HISTORY_FILE.read_text())] == ["theirs", "old"]


def test_only_an_expert_can_verify(signed_in, monkeypatch):
    history.HISTORY_FILE.write_text(json.dumps([_scan("s1", "farmer-1")]))
    assert client.patch("/api/history/s1/verify", json={}).status_code == 403
    monkeypatch.setattr(auth, "EXPERT_USER_IDS", {"expert-1"})
    signed_in("expert-1", "+919000000009")
    assert client.patch("/api/history/s1/verify", json={}).json()["expert_status"] == "Verified by KVK"


def test_farm_records_are_private_and_old_ones_do_not_crash(signed_in):
    old = {"farmer_id": "a1", "name": "Ramesh", "phone": "9000000001", "preferred_language": "te", "location": "Guntur"}
    farmers.FARMERS_FILE.write_text(json.dumps({"a1": {**old, "user_id": "farmer-1"}, "b2": {**old, "farmer_id": "b2"}}))
    body = client.get("/api/farmers").json()
    assert [f["farmer_id"] for f in body] == ["a1"] and body[0]["days_after_sowing"] is None
    assert client.get("/api/farmers/a1").status_code == 200 and client.get("/api/farmers/b2").status_code == 404


@pytest.mark.parametrize("label, name", [
    ("Rice blast disease", "Rice Blast"),
    ("Mango___healthy", "Healthy Mango Leaf"),
    ("Mango___Unseen_spot", "Mango — Unseen Spot"),
    ("Mango___blast", "Mango — Blast"),  # never the rice advice
])
def test_advice_for_labels_outside_the_list(label, name):
    guidance = recommendation_service.get_guidance(label)
    assert guidance.name == name
    if label.startswith("Mango"):
        advice = " ".join(guidance.treatments + guidance.organic_controls)
        assert not re.search(r"\d+(\.\d+)? ?(ml|g|kg|ppm)\b", advice, re.I)


def test_every_listed_disease_still_has_its_own_advice():
    assert all(recommendation_service.get_guidance(key).disease_id == item["disease_id"] for key, item in DISEASE_DB.items())


def _weather(rain, wind=5, available=True):
    day = SprayWindowDay(date="2026-12-25", max_temp_c=30, rain_mm=rain, wind_kmh=wind, status="Caution", reason="")
    return WeatherAlert(available=available, humidity_percent=60, temperature_c=28, spray_windows=[day])


@pytest.mark.parametrize("weather, titles", [
    (_weather(60), ["Heavy Rainfall Alert"]), (_weather(30), ["Moderate Rain Expected"]), (_weather(0, wind=60), ["Strong Winds"]),
    (_weather(0), []), (_weather(None, wind=None), []), (WeatherAlert(available=False), []),
])
def test_alerts_come_from_the_real_forecast(monkeypatch, weather, titles):
    monkeypatch.setattr(alerts.weather_service, "get_alert", lambda **_: weather)
    body = client.get("/api/alerts?location=Guntur&growth_stage=Tillering").json()
    assert [a["title"] for a in body["alerts"]] == titles
    assert "urea" not in json.dumps(body).lower()
