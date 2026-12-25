"""Finding a field by its old survey number: in the app, and through the voice agent.

What must hold: a new (LPM) number is never searched on the old map, no plot is used or saved until
the farmer says it is theirs, and where their land is goes to neither the model nor the audit log.
"""
import asyncio
import json
import sqlite3
import struct
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app.data import field_store
from app.main import app
from app.services import web_agent_service as mod
from app.services.gemini_agent import AgentMessage, FunctionCall, ToolCall
from app.services.plot_service import number_keys, plot_service
from app.services.web_agent_service import WebAgentService

client = TestClient(app)
PLACE = {"village": "Kolakalur", "mandal": "Tenali", "district": "Guntur"}


def _square(lon, lat, d=0.001):
    pts = [(lon, lat), (lon + d, lat), (lon + d, lat + d), (lon, lat + d), (lon, lat)]
    return struct.pack("<BIII", 1, 3, 1, 5) + b"".join(struct.pack("<2d", *p) for p in pts)


@pytest.fixture(autouse=True)
def small_map(tmp_path, monkeypatch):
    path = tmp_path / "plots.db"
    db = sqlite3.connect(path)
    db.executescript("""CREATE TABLE villages (id INTEGER, district TEXT, mandal TEXT, village TEXT);
        CREATE TABLE plots (id INTEGER, label TEXT, shape BLOB); CREATE TABLE keys (village INTEGER, key TEXT, plot INTEGER);
        INSERT INTO villages VALUES (1,'Guntur','Tenali','Kolakalur'),(2,'Guntur','Bapatla','Rampuram'),(3,'Krishna','Gudivada','Rampuram'),
        (4,'Guntur','Tenali','Pedapalli'),(5,'Guntur','Tenali','Pedapali');""")
    for i, (v, label) in enumerate([(1, "45"), (1, "7/A"), (1, "7/B"), (2, "45"), (3, "45"), (4, "9"), (5, "9")], 1):
        db.execute("INSERT INTO plots VALUES (?,?,?)", (i, label, _square(80 + i / 100, 16)))
        db.executemany("INSERT INTO keys VALUES (?,?,?)", [(v, k, i) for k in number_keys(label)])
    db.commit(); db.close()
    monkeypatch.setattr(plot_service, "path", path)


# --- the app ------------------------------------------------------------------------------

def _post(**changes):
    return client.post("/api/geo/plots", json={**PLACE, "survey_number": "45", "number_type": "old", **changes})


def test_a_farmer_must_be_signed_in():
    assert client.get("/api/geo/plot-villages?q=Kolakalur").status_code == 401
    assert _post().status_code == 401


def test_village_then_number_gives_the_outline(signed_in):
    assert client.get("/api/geo/plot-villages?q=kolakalur").json()[0] == PLACE
    found = _post().json()
    assert found["match"] == "exact" and len(found["plots"]) == 1
    outline = found["plots"][0]["boundary"]
    assert len(outline) == 4, "one point for each corner, without repeating the first"
    assert outline[0] == {"lat": 16.0, "lon": 80.01}


def test_every_match_is_returned(signed_in):
    assert [p["label"] for p in _post(survey_number="7").json()["plots"]] == ["7/A", "7/B"]


@pytest.mark.parametrize("kind", ["new", "unsure", "", None])
def test_only_an_old_number_is_searched(signed_in, kind):
    assert _post(number_type=kind).status_code == 422


def test_a_number_not_on_the_map_is_not_guessed(signed_in):
    found = _post(survey_number="44").json()
    assert found["plots"] == [] and found["nearest"]


def test_no_map_file_is_said_plainly(signed_in, monkeypatch, tmp_path):
    monkeypatch.setattr(plot_service, "path", tmp_path / "missing.db")
    assert _post().status_code == 503
    assert client.get("/api/geo/plot-villages?q=Kolakalur").status_code == 503


# --- the voice agent ----------------------------------------------------------------------

def _call(tool, /, **args):
    return AgentMessage(content="", tool_calls=[
        ToolCall(id=f"call_{tool}", function=FunctionCall(name=tool, arguments=json.dumps(args)))])


@pytest.fixture
def agent(monkeypatch):
    service = WebAgentService()
    service.scripted, service.asked, service.saved = [], [], []

    async def fake_chat(system, messages, tools=None, must_use=""):
        service.asked.append(json.dumps([system, messages], ensure_ascii=False))
        return service.scripted.pop(0) if service.scripted else AgentMessage(content="Which crop is in it?")

    def fake_save(**kwargs):
        service.saved.append(kwargs)
        return {"field_id": "fld_1", "name": kwargs["name"], "center_lat": kwargs["center_lat"], "center_lon": kwargs["center_lon"],
                "usable_for_prediction": True, "not_usable_because": ""}

    monkeypatch.setattr(mod, "chat", fake_chat)
    monkeypatch.setattr(mod, "_audit", lambda *a, **k: None)
    monkeypatch.setattr(field_store, "save_field", fake_save)
    return service


def _start(service, language="en"):
    return service.start({"user_id": "farmer-1", "phone": "9000000001"}, language)


def _find(service, session, **changes):
    service.scripted.append(_call("find_my_plot", **{
        "village": "Kolakalur", "survey_number": "45", "number_type": "old", **changes}))
    return asyncio.run(service.turn(session, "find my field"))


def _answer(service, session, **answer):
    return asyncio.run(service.resume_action(session, "call_find_my_plot", answer))


def test_find_confirm_then_save(agent):
    session = _start(agent)
    shown = _find(agent, session)
    assert shown["action"]["kind"] == "confirm_plot"
    assert shown["action"]["details"]["mandal"] == "Tenali"
    assert "old" in shown["reply"] and agent.saved == []

    _answer(agent, session, confirmed=True, plot_id=1)
    assert "outline is on the farmer's screen" not in agent.asked[-1], "the model still reads the earlier note"
    assert agent.saved == [], "confirming the outline is not yet permission to save"

    agent.scripted.append(_call("save_my_plot", crop="Paddy (Rice)"))
    asked = asyncio.run(agent.turn(session, "paddy"))
    assert asked["outcome"] == "confirm" and agent.saved == []
    assert asyncio.run(agent.turn(session, "yes"))["outcome"] == "written"
    assert len(agent.saved) == 1
    saved = agent.saved[0]
    assert (round(saved["center_lat"], 4), round(saved["center_lon"], 4)) == (16.0005, 80.0105), "the middle of the area"
    assert "boundary" not in saved and "acreage" not in saved, "a survey number is not the farmer's own field"
    assert agent.saved[0]["user_id"] == "farmer-1"
    assert not any("80.01" in said for said in agent.asked), "the location went to the model"

    agent.scripted.append(_call("save_my_plot", crop="Paddy (Rice)"))
    assert asyncio.run(agent.turn(session, "save it"))["outcome"] == "answered", "the same plot was offered twice"


@pytest.mark.parametrize("kind", ["new", "unknown", ""])
def test_the_agent_never_searches_a_new_number(agent, kind):
    session = _start(agent)
    assert not _find(agent, session, number_type=kind).get("action")


def test_a_repeated_village_name_is_asked_about(agent):
    session = _start(agent)
    assert not _find(agent, session, village="Rampuram").get("action")
    assert "Bapatla" in agent.asked[-1] and "Gudivada" in agent.asked[-1]
    assert _find(agent, session, village="Rampuram", mandal="Gudivada")["action"]["details"]["district"] == "Krishna"


def test_two_villages_that_sound_alike(agent):
    session = _start(agent)
    assert not _find(agent, session, village="Pedapalliu", mandal="Tenali", survey_number="9").get("action")
    found = _find(agent, session, village="Pedapali", mandal="Tenali", survey_number="9")
    assert found["action"]["details"]["village"] == "Pedapali"


@pytest.mark.parametrize("spoken", ["Kolakaluru", "kolakaloor", "KOLAKALUR", "Kolakallur"])
def test_a_village_is_found_however_it_is_spelled(agent, spoken):
    assert _find(agent, _start(agent), village=spoken)["action"]["details"]["village"] == "Kolakalur"


@pytest.mark.parametrize("answer", [
    {"rejected": True}, {"cancelled": True}, {}, {"confirmed": True}, {"confirmed": True, "plot_id": 4}])
def test_nothing_can_be_saved_without_a_yes_to_a_plot_that_was_shown(agent, answer):
    session = _start(agent)
    _find(agent, session)
    asked = len(agent.asked)
    reply = _answer(agent, session, **answer)["reply"]
    assert len(agent.asked) == asked, "a no is answered by code, not by the model"
    assert "not saved" in reply
    assert session.confirmed_plot is None
    agent.scripted.append(_call("save_my_plot", crop="Paddy (Rice)"))
    assert asyncio.run(agent.turn(session, "save it"))["outcome"] == "answered"
    assert agent.saved == []


@pytest.mark.parametrize("language", ["te", "hi", "ta", "kn"])
def test_the_save_question_is_in_the_farmers_language(agent, language):
    session = _start(agent, language)
    _find(agent, session)
    _answer(agent, session, confirmed=True, plot_id=1)
    agent.scripted.append(_call("save_my_plot", crop="Paddy"))
    question = asyncio.run(agent.turn(session, "paddy"))["confirm"]
    assert "Shall" not in question and "not given" not in question and "{" not in question


def test_the_audit_does_not_record_where_the_land_is(monkeypatch):
    written = []

    @contextmanager
    def fake_database():
        yield lambda sql, *values: written.append(values)

    monkeypatch.setattr(mod, "database", fake_database)
    session = _start(WebAgentService())
    mod._audit(session, "find_my_plot", {"village": "Kolakalur", "survey_number": "45"}, False, None, "ok", "Kolakalur 45")
    assert "find_my_plot" in written[0] and "Kolakalur" not in str(written) and "45" not in written[0][3]
