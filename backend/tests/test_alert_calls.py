"""Calls about farm alerts. Exotel is always replaced here: no test can ring a phone."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.data import alert_call_store as store
from app.main import app
from app.routers import alerts, exotel_live
from app.routers.auth import _get_current_user
from app.services import alert_calls
from app.services.call_agent_service import TEXT
from app.services.phone_voice import greeting
from app.services.weather_service import INDIA
from conftest import needs_db
from tests.test_exotel_live import path, spoke  # noqa: F401
from tests.test_vobiz_phone import phone  # noqa: F401

NOON = datetime(2026, 12, 25, 12, tzinfo=INDIA)
FARMER = {"user_id": "u1", "phone": "9000000001", "preferred_language": "te"}


def alert(i="a1", code="heavy_rain", read=False, **values):
    return {"id": i, "code": code, "values": values or {"rain": 60}, "farm": "Tenali", "read": read}


@pytest.fixture
def setup(monkeypatch):
    for name in ("ACCOUNT_SID", "API_KEY", "API_TOKEN", "FLOW_ID"):
        monkeypatch.setenv(f"EXOTEL_{name}", "x")
    monkeypatch.setenv("EXOTEL_NUMBER", "08000000000")
    monkeypatch.setenv("ALERT_CALLS", "on")
    monkeypatch.setenv("ALERT_CALLS_A_DAY", "5")
    box = {"farmers": [FARMER], "alerts": [alert()], "told": set(), "today": 0, "rung": [], "placed": [], "claims": True}
    monkeypatch.setattr(store, "farmers_to_check", lambda day: box["farmers"])
    monkeypatch.setattr(store, "calls_on", lambda day: box["today"])
    monkeypatch.setattr(store, "already_told", lambda user: box["told"])
    monkeypatch.setattr(store, "claim", lambda *a: box["claims"])
    monkeypatch.setattr(store, "placed", lambda call_id, status, sid=None: box["placed"].append((status, sid)))
    monkeypatch.setattr(alerts, "alerts_for", lambda user, language="en": {"alerts": box["alerts"]})
    monkeypatch.setattr(alert_calls, "_refused", {})
    monkeypatch.setattr(alert_calls.alert_store, "told_ids", lambda user: box.get("heard", set()))
    monkeypatch.setattr(alert_calls.alert_store, "to_tell", lambda phone, most: [])
    monkeypatch.setattr(alert_calls, "_line_works", lambda: True)
    monkeypatch.setattr(alert_calls, "_ring", lambda number, call_id: box["rung"].append(number) or "CA9")
    real = alert_calls.plan
    monkeypatch.setattr(alert_calls, "plan", lambda now=NOON: real(now))
    return box


def test_a_farmer_who_agreed_is_called_once_with_all_new_alerts(setup):
    setup["alerts"] = [alert("a1"), alert("a2", "rain_ahead", rain=34, date="2026-12-28"), alert("a3", read=True)]
    said = alert_calls.plan()[0]
    assert said["alert_ids"] == ["a1", "a2"] and "60" in said["words"] and "28 డిసెంబర్" in said["words"] and "{{" not in said["words"]
    assert alert_calls.run_due() == 1 and setup["rung"] == ["9000000001"] and setup["placed"] == [("ringing", "CA9")]


@pytest.mark.parametrize("change", [
    {"alerts": []}, {"alerts": [alert(read=True)]}, {"told": {"a1"}}, {"heard": {"a1"}}, {"farmers": []}, {"today": 5}, {"claims": False},
    {"farmers": [{**FARMER, "phone": "12345"}]},
])
def test_nobody_is_called(setup, change):
    setup.update(change)
    assert alert_calls.run_due() == 0 and setup["rung"] == []


def test_switched_off_or_not_set_up_or_line_down(setup, monkeypatch):
    monkeypatch.setattr(alert_calls, "_line_works", lambda: False)
    assert alert_calls.run_due() == 0
    monkeypatch.setattr(alert_calls, "_line_works", lambda: True)
    for name, value in (("ALERT_CALLS", ""), ("EXOTEL_API_TOKEN", "")):
        with monkeypatch.context() as m:
            m.setenv(name, value)
            assert alert_calls.run_due() == 0
    assert setup["rung"] == []


@pytest.mark.parametrize("hour, calls", [(8, 0), (9, 1), (18, 1), (19, 0), (23, 0)])
def test_only_in_the_day(setup, hour, calls):
    assert len(alert_calls.plan(NOON.replace(hour=hour))) == calls


def test_a_refused_call_is_not_tried_again_at_once(setup, monkeypatch):
    def refused(*_):
        request = httpx.Request("POST", "https://x")
        raise httpx.HTTPStatusError("no", request=request, response=httpx.Response(403, request=request))
    monkeypatch.setattr(alert_calls, "_ring", refused)
    assert alert_calls.run_due() == 0 and setup["placed"] == [("failed", None)]


def test_after_a_kyc_refusal_no_other_farmer_is_tried_that_day(setup, monkeypatch):
    setup["farmers"] = [FARMER, {**FARMER, "user_id": "u2", "phone": "9000000002"}]

    def refused(number, _):
        setup["rung"].append(number)
        request = httpx.Request("POST", "https://x")
        raise httpx.HTTPStatusError("no", request=request, response=httpx.Response(403, text="Your account is not yet KYC compliant", request=request))
    monkeypatch.setattr(alert_calls, "_ring", refused)
    assert alert_calls.run_due() == 0 and setup["rung"] == ["9000000001"] and not alert_calls.switched_on()


@pytest.mark.parametrize("said, wanted", [
    ("అవును", True), ("సరే చెప్పండి", True), ("Yes.", True), ("yes, tell me about my farm", True), ("हाँ बताइए", True),
    ("వద్దు", False), ("No thanks", False), ("नहीं", False),
    ("నా పంట పెరగడం లేదు", None), ("my crop is not growing", None), ("రేపు వర్షం పడుతుందా?", None),
    ("ok how do I treat blast in paddy", None), ("no, how do I treat blast", None), ("", None)])
def test_a_yes_a_no_or_a_question_after_the_offer(said, wanted):
    assert alert_calls.wants_news(said) is wanted


@pytest.mark.parametrize("key", ["1", "2"])
def test_a_farmer_who_rings_is_asked_before_the_news(phone, path, setup, monkeypatch, key):  # noqa: F811
    told = []
    row = {"user_id": "u1", "alert_id": "a1", "content": alert()}
    monkeypatch.setattr(alert_calls.alert_store, "to_tell", lambda number, most: [row] if number == "9000000005" else [])
    monkeypatch.setattr(alert_calls.alert_store, "told", lambda user, ids: told.append((user, ids)))
    monkeypatch.setattr(store, "answered", lambda sid: None)
    with phone.websocket_connect(path) as ws:
        start(ws, "09000000005")
        spoke(ws)
        opening = " ".join(t for _, t in phone.spoken)
        assert alert_calls.TEXT["te"]["offer"] in opening and "60" not in opening and not told
        phone.spoken.clear()
        ws.send_json({"event": "dtmf", "stream_sid": "MZ1", "dtmf": {"digit": key}})
        spoke(ws)
        ws.send_json({"event": "stop", "stream_sid": "MZ1"})
    said = " ".join(t for _, t in phone.spoken)
    if key == "1":
        assert alert_calls.TEXT["te"]["news"] in said and "60" in said and told == [("u1", ["a1"])]
    else:   # not told, so it is offered again next time
        assert "60" not in said and TEXT["speak_now"]["te"] in said and not told


def test_the_request_to_exotel(monkeypatch):
    for name in ("ACCOUNT_SID", "API_KEY", "API_TOKEN", "NUMBER", "FLOW_ID"):
        monkeypatch.setenv(f"EXOTEL_{name}", name.lower())
    sent = {}

    def post(url, **more):
        sent.update(url=url, **more)
        return httpx.Response(200, json={"Call": {"Sid": "CA7"}}, request=httpx.Request("POST", url))
    monkeypatch.setattr(alert_calls.httpx, "post", post)
    assert alert_calls._ring("9000000001", "c1") == "CA7"
    assert sent["url"] == "https://api.exotel.com/v1/Accounts/account_sid/Calls/connect.json" and sent["auth"] == ("api_key", "api_token")
    assert sent["data"]["From"] == "+919000000001" and sent["data"]["Url"] == "http://my.exotel.com/account_sid/exoml/start_voice/flow_id"


def start(ws, caller):
    ws.send_json({"event": "start", "stream_sid": "MZ1", "start": {"stream_sid": "MZ1", "call_sid": "CA9", "from": caller}})


def test_the_farmer_hears_the_alert_and_can_stop_calls(phone, path, setup, monkeypatch):  # noqa: F811
    stopped = []
    monkeypatch.setattr(store, "answered", lambda sid: {**FARMER, "language": "te", "words": "మీ పొలంలో వర్షం."} if sid == "CA9" else None)
    monkeypatch.setattr(store, "set_agreed", lambda user, on: stopped.append((user, on)))
    with phone.websocket_connect(path) as ws:
        start(ws, "08000000000")
        spoke(ws)
        assert [c.caller for c in exotel_live.live] == ["9000000001"]
        ws.send_json({"event": "dtmf", "stream_sid": "MZ1", "dtmf": {"digit": "9"}})
        spoke(ws)
        ws.send_json({"event": "stop", "stream_sid": "MZ1"})
    assert [t for _, t in phone.spoken] == ["మీ పొలంలో వర్షం.", alert_calls.TEXT["te"]["stopped"]] and stopped == [("u1", False)]


@pytest.mark.parametrize("caller, kept", [("08000000000", ""), ("9000000002", "9000000002")])
def test_an_ordinary_call_is_greeted_and_our_number_is_not_a_farmer(phone, path, setup, monkeypatch, caller, kept):  # noqa: F811
    monkeypatch.setattr(store, "answered", lambda sid: None)
    with phone.websocket_connect(path) as ws:
        start(ws, caller)
        spoke(ws)
        assert [c.caller for c in exotel_live.live] == [kept]
        ws.send_json({"event": "stop", "stream_sid": "MZ1"})
    assert [t for _, t in phone.spoken] == [greeting("te")]


def test_the_phone_says_the_same_as_the_page():
    for lang, text in alert_calls.TEXT.items():
        page = json.loads((Path(__file__).resolve().parents[2] / f"frontend/public/locales/{lang}/translation.json").read_text(encoding="utf-8"))["alerts"]
        assert text["alerts"] == {k: v["body"] for k, v in page.items() if isinstance(v, dict) and "body" in v} and len(text["months"]) == 12


@needs_db
def test_in_the_real_tables(monkeypatch, db_user, _rolled_back_database):
    run = _rolled_back_database
    run((Path(__file__).resolve().parents[1] / "db/011_alert_calls.sql").read_text(encoding="utf-8"))
    db_user("call-1", "9000000081")
    monkeypatch.setitem(app.dependency_overrides, _get_current_user, lambda: {"user_id": "call-1"})
    client, day = TestClient(app), NOON.date()
    mine = lambda d: [f for f in store.farmers_to_check(d) if f["user_id"] == "call-1"]  # noqa: E731
    assert client.get("/api/alerts/calls").json()["on"] is False and mine(day) == []
    assert client.post("/api/alerts/calls", json={"on": True}).json()["on"] is True and len(mine(day)) == 1
    assert store.claim("c1", "call-1", day, ["a1"], "te", "hello") and not store.claim("c2", "call-1", day, ["a1"], "te", "hello")
    assert mine(day) == [] and store.already_told("call-1") == set()
    store.placed("c1", "ringing", "CA-test-1")
    assert store.answered("CA-other") is None and store.answered("CA-test-1")["phone"] == "9000000081"
    store.placed("c1", "ringing")
    assert store.already_told("call-1") == {"a1"}
    for n in (1, 2):
        store.claim(f"d{n}", "call-1", day + timedelta(days=n), ["a2"], "te", "hello")
    assert store.already_told("call-1") == {"a1", "a2"}   # nobody answered twice, so stop
    client.post("/api/alerts/calls", json={"on": False})
    assert mine(day + timedelta(days=9)) == []
