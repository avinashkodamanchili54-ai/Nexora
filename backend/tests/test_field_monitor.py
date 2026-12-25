"""The daily satellite check, saved readings, and answers made from them."""
import asyncio
import json
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

from app.data import field_store, reading_store
from app.data.store import DatabaseUnavailable
from app.services import call_agent_service as calls
from app.services import field_monitor as fm
from app.services import web_agent_service as web
from app.services.gemini_agent import AgentMessage, FunctionCall, ToolCall

TODAY = date.today()
RING = [[80.0, 16.0], [80.002, 16.0], [80.002, 16.002], [80.0, 16.002]]


def field(field_id="f1", **changes):
    return {"field_id": field_id, "name": "north plot", "district": "Guntur", "boundary": [], "acreage": None, "season": None,
            "center_lat": 16.0, "center_lon": 80.0, "growth_stage": "", "days_after_sowing": None, "consent_monitoring": True, **changes}


def good(days_old=3, view="area"):
    readings = [{"date": str(TODAY - timedelta(days=d)), "ndvi": v, "ndmi": 0.1, "clear_percent": 100, "pixels": 50}
                for d, v in ((days_old + 40, 0.3), (days_old + 35, 0.3), (days_old, 0.6))]
    return {"available": True, "reason": None, "message": None, "view": view, "acres": 2.0 if view == "field" else None,
            "readings": readings, "latest": {**readings[-1], "days_old": days_old}, "trend": "rising", "recent": True,
            "source": "test", "images_failed": 0}


BROKEN = {"available": False, "reason": "satellite_unavailable", "readings": [], "latest": None}


@pytest.fixture
def world(monkeypatch):
    """Saved checks in a dict, and a satellite that counts how often it is read."""
    class World:
        saved, reads, result, newest, slow = {}, [], good(), TODAY - timedelta(days=3), 0
    w = World()
    w.saved, w.reads = {}, []

    def read(lat, lon, ring):
        w.reads.append((lat, lon, ring))
        time.sleep(w.slow)
        return w.result

    monkeypatch.setattr(fm.geospatial_service, "field_health", read)
    monkeypatch.setattr(fm.geospatial_service, "newest_image", lambda lon, lat: w.newest)
    monkeypatch.setattr(reading_store, "latest", lambda f, p: w.saved.get((f, p)))
    monkeypatch.setattr(reading_store, "save", lambda f, p, r, n: w.saved.__setitem__(
        (f, p), {"checked_on": TODAY, "newest_image": n, "result": r}))
    monkeypatch.setattr(reading_store, "checked_today", lambda f: [row.update(checked_on=TODAY) for (i, _), row in w.saved.items() if i == f])
    return w


def yesterday(world):
    for row in world.saved.values():
        row["checked_on"] = TODAY - timedelta(days=1)


# --- the daily check ----------------------------------------------------------------------

def test_a_second_run_reads_nothing_twice(world):
    assert fm.check_field(field()) == "read"
    assert fm.check_field(field()) == "done today"
    yesterday(world)
    assert fm.check_field(field()) == "no new image"
    assert len(world.reads) == 1
    yesterday(world)
    world.newest = TODAY
    assert fm.check_field(field()) == "read" and len(world.reads) == 2


def test_when_the_catalogue_is_silent_the_images_are_read(world):
    fm.check_field(field())
    yesterday(world)
    world.newest = None
    assert fm.check_field(field()) == "read"


def test_a_failed_read_keeps_the_last_good_result(world):
    fm.check_field(field())
    yesterday(world)
    world.newest, world.result = TODAY, BROKEN
    assert fm.check_field(field()) == "failed"
    assert next(iter(world.saved.values()))["result"]["available"]


def test_one_bad_field_does_not_stop_the_rest(world, monkeypatch):
    monkeypatch.setattr(field_store, "fields_for_monitoring", lambda: [field("bad", boundary=[["x"]]), field("f2")])
    assert fm.check_all() == {"failed": 1, "read": 1}


def test_a_moved_field_is_read_again(world):
    fm.check_field(field())
    assert fm.check_field(field(center_lat=16.5)) == "read"


def test_a_point_is_read_as_an_area_and_an_outline_as_a_field():
    assert fm.place_of(field()).ring is None
    assert len(fm.place_of(field(boundary=RING)).ring) == 4
    assert fm.place_of(field(center_lat=None)) is None


# --- answers ------------------------------------------------------------------------------

def test_a_saved_result_ages(world):
    fm.check_field(field())
    row = next(iter(world.saved.values()))
    row["result"] = {**good(days_old=45), "latest": {**good(45)["latest"], "days_old": 2}}
    result = fm.result_for(field(), wait=1)
    assert result["latest"]["days_old"] == 45 and not result["recent"] and result["trend"] == "unknown"


def test_a_slow_first_read_says_wait_then_answers(world):
    world.slow = 0.5
    assert fm.spoken_answer(field(), "en", wait=0.05) == fm.field_answer_service.text("waiting", "en")
    assert fm.spoken_answer(field(), "en", wait=0.05) == fm.field_answer_service.text("waiting", "en")
    time.sleep(0.8)
    assert "rising" in fm.spoken_answer(field(), "en", wait=0.05)
    assert len(world.reads) == 1, "asking twice read the images twice"


@pytest.mark.parametrize("language", ["en", "te", "hi", "ta", "kn"])
def test_a_point_is_never_called_the_farmers_field(world, language):
    said = fm.spoken_answer(field(), language, wait=2)
    t = fm.field_answer_service.TEXT[language]
    assert t["areaSummary"].replace("{{place}}", "north plot") in said and "{" not in said
    assert t["fieldSummary"].split("{{")[0] not in said


def test_without_the_new_table_the_answer_still_comes(world, monkeypatch):
    def down(*_):
        raise DatabaseUnavailable("UndefinedTable")
    monkeypatch.setattr(reading_store, "latest", down)
    monkeypatch.setattr(reading_store, "save", down)
    assert "rising" in fm.spoken_answer(field(), "en", wait=2)


def _call(tool, **args):
    return ToolCall(id=f"c_{tool}", function=FunctionCall(name=tool, arguments=json.dumps(args)))


@pytest.fixture
def agent(world, monkeypatch):
    service, service_script = web.WebAgentService(), []

    async def chat(system, messages, tools=None, must_use=""):
        return service_script.pop(0) if service_script else AgentMessage(content="The crop may be maturing.")

    monkeypatch.setattr(web, "chat", chat)
    monkeypatch.setattr(web, "_audit", lambda *a, **k: None)
    monkeypatch.setattr(field_store, "get_field", lambda i, u: field() if i == "f1" else None)
    monkeypatch.setattr(field_store, "list_fields", lambda u: [field()])
    service.script = service_script
    return service


def _ask(service, session, text):
    return asyncio.run(service.turn(session, text))


def test_the_model_adds_nothing_to_a_satellite_answer(agent):
    session = agent.start({"user_id": "u"}, "en")
    agent.script += [AgentMessage(content="", tool_calls=[_call("get_my_fields")]),
                     AgentMessage(content="", tool_calls=[_call("get_field_health", field_id="f1")])]
    reply = _ask(agent, session, "how is my field from the satellite")["reply"]
    assert reply == fm.spoken_answer(field(), "en", wait=2)
    assert "maturing" not in reply


def test_daily_checks_start_only_after_a_yes_to_the_right_field(agent, monkeypatch):
    changed = []
    monkeypatch.setattr(field_store, "update_field", lambda i, u, values: changed.append((i, u, values)))
    session = agent.start({"user_id": "u"}, "en")
    agent.script.append(AgentMessage(content="", tool_calls=[_call("start_daily_check", field_id="f1", field_name="north plot")]))
    assert "north plot" in _ask(agent, session, "check it daily")["confirm"] and not changed
    _ask(agent, session, "yes")
    assert changed == [("f1", "u", {"consent_monitoring": True})]
    agent.script.append(AgentMessage(content="", tool_calls=[_call("start_daily_check", field_id="f1", field_name="other")]))
    _ask(agent, session, "check it daily")
    _ask(agent, session, "yes")
    assert len(changed) == 1


def test_a_phone_caller_hears_only_their_own_field(agent, monkeypatch):
    seen = []
    monkeypatch.setattr(calls, "get_user", lambda phone: seen.append(phone) or ({"user_id": "u"} if phone == "9000000001" else None))
    monkeypatch.setattr(field_store, "list_fields", lambda u: [field()] if u == "u" else pytest.fail("asked for a stranger"))
    say = lambda caller, i: asyncio.run(calls.CallAgentService().phone_turn(i, "en", "what does the satellite show", caller))  # noqa: E731
    assert "rising" in say("+919000000001", "a")["reply"]
    need = fm.field_answer_service.text("needField", "en")
    assert say("+918888888888", "b")["reply"] == need and say("", "c")["reply"] == need
    assert seen == ["9000000001", "8888888888"]


# --- the real tables, undone after the test -----------------------------------------------

def test_saved_in_the_database(db_user, _rolled_back_database):
    run = _rolled_back_database
    run(Path(__file__).resolve().parents[1].joinpath("db/009_field_checks.sql").read_text())
    owner = db_user()["user_id"]
    yes = field_store.save_field(owner, name="a", center_lat=16.0, center_lon=80.0, consent_monitoring=True)
    no = field_store.save_field(owner, name="b", center_lat=16.0, center_lon=80.0)
    nowhere = field_store.save_field(owner, name="c", consent_monitoring=True)
    ids = {f["field_id"] for f in field_store.fields_for_monitoring()}
    assert yes["field_id"] in ids and not {no["field_id"], nowhere["field_id"]} & ids
    key = fm.place_of(yes).key
    for _ in range(2):
        reading_store.save(yes["field_id"], key, good(), TODAY)
    row = reading_store.latest(yes["field_id"], key)
    assert row["result"]["latest"]["ndvi"] == 0.6 and row["checked_on"] == TODAY == row["newest_image"]
    assert reading_store.latest(yes["field_id"], "elsewhere") is None
    assert run("SELECT count(*) AS n FROM public.field_readings WHERE field_id = %s", yes["field_id"])[0]["n"] == 3
