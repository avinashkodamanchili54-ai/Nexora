"""Alerts for the farms a login saved. They come only from the forecast and the saved satellite check."""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.data import alert_store, field_store
from app.data.store import DatabaseUnavailable
from app.main import app
from app.models.schemas import SprayWindowDay, WeatherAlert
from app.routers import alerts
from app.routers.auth import _get_current_user
from app.services import farm_weather
from conftest import needs_db

client = TestClient(app)


def weather(rain=0, available=True):
    day = SprayWindowDay(date="2026-12-25", max_temp_c=30, rain_mm=rain, wind_kmh=5, status="Caution", reason="")
    return WeatherAlert(available=available, humidity_percent=60, temperature_c=28, spray_windows=[day])


def farm(name, lat=16.5):
    return {"field_id": f"fld_{name}", "name": name, "center_lat": lat, "center_lon": 81.9 if lat else None, "land": {"village": name}}


def satellite(trend="falling", recent=True):
    return {"available": True, "recent": recent, "trend": trend, "latest": {"date": (date.today() - timedelta(days=3)).isoformat()}}


@pytest.fixture
def ask(monkeypatch):
    asked = []
    monkeypatch.setattr(alert_store, "weather_of", lambda ids: {})
    monkeypatch.setattr(alert_store, "save_weather", lambda rows: None)
    monkeypatch.setattr(alert_store, "save", lambda user, found: {})
    monkeypatch.setattr(alert_store, "unread_photos", lambda user: [])
    monkeypatch.setattr(alerts.scan_store, "latest_scan", lambda user: None)

    def run(farms, report=None, checks=None):
        monkeypatch.setitem(app.dependency_overrides, _get_current_user, lambda: {"user_id": "u1"})
        monkeypatch.setattr(alerts.field_store, "list_fields", lambda user: asked.append(user) or farms)
        monkeypatch.setattr(farm_weather.weather_service, "get_alert", lambda lat, lon: (report or {}).get(lat, weather()))
        monkeypatch.setattr(alerts.field_monitor, "saved_result", lambda f: (checks or {}).get(f["field_id"]))
        body = client.get("/api/alerts/my-farms").json()
        assert asked == ["u1"]
        return body
    return run


def test_a_login_is_needed():
    assert client.get("/api/alerts/my-farms").status_code == 401


def test_each_alert_names_its_own_farm_and_the_worst_comes_first(ask):
    body = ask([farm("A", 16.5), farm("B", 17.5)], {16.5: weather(30), 17.5: weather(80)})
    assert [(a["farm"], a["code"], a["values"]) for a in body["alerts"]] == [("B", "heavy_rain", {"rain": 80}), ("A", "moderate_rain", {"rain": 30})]
    assert len({a["id"] for a in body["alerts"]}) == 2 and body["farms"] == 2 and body["unchecked"] == []


@pytest.mark.parametrize("check, codes", [
    (satellite(), ["greenness_falling"]), (satellite("steady"), []), (satellite("unknown"), []),
    (satellite(recent=False), []), ({"available": False, "reason": "no_clear_view"}, []), (None, []),
])
def test_satellite_alert_needs_a_recent_real_fall(ask, check, codes):
    assert [a["code"] for a in ask([farm("A")], checks={"fld_A": check})["alerts"]] == codes


def test_a_farm_that_could_not_be_checked_is_named(ask):
    body = ask([farm("A"), farm("B", None), farm("C", 18.0)], {16.5: weather(available=False)})
    assert body["alerts"] == [] and body["unchecked"] == ["A", "B"]


def photo(**changes):
    now = datetime.now(timezone.utc) - timedelta(days=changes.pop("days", 1))
    return {"scan_id": "s1", "disease_id": "blast", "disease_name": "Paddy (Rice) — Rice Blast", "confidence": 0.95,
            "model_mode": "convnext-tiny (paddy-doctor-v3)", "created_at": now, "timestamp": now.isoformat(), **changes}


@pytest.mark.parametrize("scan, shown", [
    (photo(), True), (photo(days=8), False), (photo(confidence=0.42), False), (None, False),
    (photo(disease_id="normal", disease_name="Paddy (Rice) — Normal"), False),
    (photo(disease_id="healthy", disease_name="Healthy Rice Plant"), False),
])
@pytest.mark.parametrize("farms", [[], [farm("A")]])
def test_the_last_photo_alerts_only_when_recent_sure_and_not_healthy(ask, monkeypatch, scan, shown, farms):
    ask(farms)
    monkeypatch.setattr(alerts.scan_store, "latest_scan", lambda user: scan)
    found = client.get("/api/alerts/my-farms").json()["alerts"]
    assert [(a["code"], a["values"]["disease"]) for a in found] == ([("photo_result", "Rice Blast")] if shown else [])


def test_rain_later_in_the_week_is_told_early_with_its_day():
    report = weather(0)
    report.spray_windows = [SprayWindowDay(date=f"2026-12-{25 + i}", rain_mm=mm, status="", reason="") for i, mm in enumerate((0, 0, 5, 34))]
    assert [(a["code"], a["values"]) for a in alerts._weather_alerts(report)] == [("rain_ahead", {"rain": 34, "date": "2026-12-28"})]


def test_no_farm_and_no_database(ask, monkeypatch):
    assert ask([]) == {"alerts": [], "farms": 0, "unchecked": [], "old": []}

    def down(_):
        raise DatabaseUnavailable("x")
    monkeypatch.setattr(alerts.field_store, "list_fields", down)
    assert client.get("/api/alerts/my-farms").status_code == 503


def test_every_alert_is_written_in_every_language():
    hot = weather(80).model_copy(update={"humidity_percent": 95, "temperature_c": 41})
    hot.spray_windows[0].wind_kmh = 70
    found = alerts._weather_alerts(hot) + alerts._weather_alerts(weather(30))
    values = {a["code"]: a["values"] for a in found} | {"greenness_falling": {"date": ""}, "photo_result": {"date": "", "disease": ""}, "rain_ahead": {"rain": 0, "date": ""}}
    assert len(values) == 8
    for lang in ("en", "te", "hi", "ta", "kn"):
        path = Path(__file__).resolve().parents[2] / f"frontend/public/locales/{lang}/translation.json"
        texts = json.loads(path.read_text(encoding="utf-8"))["alerts"]
        for code, numbers in values.items():
            assert texts[code]["title"] and all("{{%s}}" % n in texts[code]["body"] for n in numbers)


def saved_row(hours, report):
    return {"field_id": "fld_A", "place": farm_weather._place(farm("A")), "fetched_at": datetime.now(timezone.utc) - timedelta(hours=hours),
            "report": report.model_dump()}


def coming(rain, humidity=95):
    today = datetime.now(farm_weather.INDIA).date()
    report = weather().model_copy(update={"humidity_percent": humidity})
    report.spray_windows = [SprayWindowDay(date=(today + timedelta(days=i)).isoformat(), rain_mm=mm, status="", reason="") for i, mm in rain.items()]
    return report


@pytest.mark.parametrize("hours, live, codes, old, unchecked", [
    (0.2, None, ["heavy_rain", "high_humidity"], 0, []),     # fresh: the service is not asked
    (10, None, ["heavy_rain"], 1, []),                       # old: the forecast stays, "now" values do not
    (60, None, [], 0, ["A"]),                                # too old to use
    (10, weather(0), [], 0, []),                             # the service answers, so the saved one is not used
])
def test_saved_weather_is_used_when_the_service_is_down(ask, monkeypatch, hours, live, codes, old, unchecked):
    ask([farm("A")])
    # Yesterday's 90 mm must never be told as today's rain.
    monkeypatch.setattr(alert_store, "weather_of", lambda ids: {"fld_A": saved_row(hours, coming({-1: 90, 0: 60, 1: 0}))})
    monkeypatch.setattr(farm_weather.weather_service, "get_alert", lambda **_: live or WeatherAlert(available=False))
    body = client.get("/api/alerts/my-farms").json()
    assert [a["code"] for a in body["alerts"]] == codes and len(body["old"]) == old and body["unchecked"] == unchecked
    assert all(a["values"].get("rain", 60) == 60 for a in body["alerts"])


def test_weather_saved_for_another_point_is_not_used(ask, monkeypatch):
    ask([farm("A")])
    monkeypatch.setattr(alert_store, "weather_of", lambda ids: {"fld_A": {**saved_row(0.2, coming({0: 60})), "place": "1.0,2.0"}})
    assert client.get("/api/alerts/my-farms").json()["alerts"] == []


@needs_db
def test_weather_and_read_marks_in_the_real_tables(monkeypatch, db_user, _rolled_back_database):
    for name in ("010_alerts.sql", "012_farm_alerts.sql"):
        _rolled_back_database((Path(__file__).resolve().parents[1] / "db" / name).read_text(encoding="utf-8"))
    db_user("alert-1", "9000000071")
    db_user("alert-2", "9000000072")
    field = field_store.save_field(user_id="alert-1", name="A", center_lat=16.5, center_lon=81.9, boundary=[], district="", acreage=1,
                                   crop="Paddy (Rice)", variety="", sowing_date=None, consent_monitoring=False)
    monkeypatch.setitem(app.dependency_overrides, _get_current_user, lambda: {"user_id": "alert-1"})
    monkeypatch.setattr(farm_weather.weather_service, "get_alert", lambda **_: coming({0: 60, 1: 0}, 50))
    first = client.get("/api/alerts/my-farms").json()["alerts"]
    assert [(a["code"], a["read"]) for a in first] == [("heavy_rain", False)]
    assert client.post("/api/alerts/read", json={"ids": [first[0]["id"]]}).json() == {"read": 1}

    def down(**_):
        raise AssertionError("fresh weather is in the database")
    monkeypatch.setattr(farm_weather.weather_service, "get_alert", down)
    again = client.get("/api/alerts/my-farms").json()
    assert [(a["code"], a["read"]) for a in again["alerts"]] == [("heavy_rain", True)] and again["unchecked"] == []
    assert again["alerts"][0]["timestamp"] == first[0]["timestamp"]   # the time it was first given, not of this look
    assert client.post("/api/alerts/read", json={"ids": [first[0]["id"]]}).json() == {"read": 0}
    assert list(alert_store.weather_of([field["field_id"]])) == [field["field_id"]]


@needs_db
def test_a_photo_result_is_saved_with_advice_and_stays_until_read(monkeypatch, db_user, _rolled_back_database):
    run = _rolled_back_database
    run((Path(__file__).resolve().parents[1] / "db/012_farm_alerts.sql").read_text(encoding="utf-8"))
    db_user("alert-3", "9000000073")
    db_user("alert-4", "9000000074")
    field_store.save_field(user_id="alert-3", name="A", center_lat=None, center_lon=None, boundary=[], district="", acreage=0.5,
                           crop="Paddy (Rice)", variety="", sowing_date=None, consent_monitoring=False)
    monkeypatch.setattr(alerts.scan_store, "latest_scan", lambda user: photo(crop_name="Paddy (Rice)", quality_score=90))
    alerts.after_scan("alert-3")    # what a finished scan does, before any page asks
    assert [(r["kind"], r["is_read"]) for r in run("SELECT kind, is_read FROM public.farm_alerts WHERE user_id = 'alert-3'")] == [("photo", False)]

    # A later healthy photo does not hide the one that was never read, and nobody else sees it.
    monkeypatch.setattr(alerts.scan_store, "latest_scan", lambda user: photo(scan_id="s2", disease_id="normal"))
    found = alerts.alerts_for("alert-3", "te")["alerts"]
    assert [a["id"] for a in found] == ["photo-s1"] and "0.5 ఎకరాలకు" in found[0]["advice"] and "1800-180-1551" in found[0]["advice"]
    assert alerts.alerts_for("alert-4")["alerts"] == []

    # The farmer rings: told once, still unread on the page.
    from app.services import alert_calls
    news = alert_calls.news_for("9000000073", "te")
    assert news["ids"] == ["photo-s1"] and "0.5 ఎకరాలకు" in news["words"] and "{{" not in news["words"]
    alert_store.told(news["user_id"], news["ids"])
    assert alert_calls.news_for("9000000073", "te") is None and alert_calls.news_for("9000000074", "te") is None
    assert len(alerts.alerts_for("alert-3")["alerts"]) == 1

    assert alert_store.mark_read("alert-4", ["photo-s1"]) == 0 and alert_store.mark_read("alert-3", ["photo-s1"]) == 1
    assert alerts.alerts_for("alert-3")["alerts"] == []
