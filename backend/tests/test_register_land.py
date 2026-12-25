"""Registering land from a phone call: the geometry, and the honesty around it.

The circle these tests check is an approximation of a field, not a measurement of one. Most of what
is tested here is that the app keeps saying so.
"""

import asyncio

import pytest

from conftest import needs_db

from app.services import agent_tools, field_geometry


# --- the geometry -------------------------------------------------------------------

@pytest.mark.parametrize("acres", [0.05, 0.5, 1.0, 2.5, 40.0, 500.0])
def test_a_circle_encloses_the_acres_it_was_asked_for(acres):
    ring = field_geometry.circle(16.3003, 80.6149, acres)
    assert field_geometry.area_acres(ring) == pytest.approx(acres, rel=0.01)


def test_longitude_is_scaled_by_latitude():
    """Without the cos(lat) correction a field comes out oval and its area is wrong."""
    ring = field_geometry.circle(16.3, 80.6, 2.0)
    width = max(p[0] for p in ring) - min(p[0] for p in ring)
    height = max(p[1] for p in ring) - min(p[1] for p in ring)
    # At 16 degrees north a degree of longitude is about 4% shorter, so the outline must be
    # correspondingly wider in degrees to be round on the ground.
    assert width > height
    assert width / height == pytest.approx(1 / 0.96, rel=0.02)


@pytest.mark.parametrize("acres", [0.0, 0.01, -1.0, 501.0, 10_000.0])
def test_an_unbelievable_size_is_refused(acres):
    with pytest.raises(ValueError):
        field_geometry.circle(16.3, 80.6, acres)


def test_a_centre_that_is_not_a_place_is_refused():
    with pytest.raises(ValueError):
        field_geometry.circle(95.0, 80.6, 1.0)


def test_half_an_acre_is_about_twenty_five_metres_across():
    """The number that decides whether satellite reading is meaningful at all: a 0.5 acre circle is
    ~5 Sentinel-2 pixels wide, so an error of 50 m reads the neighbour's crop instead."""
    assert field_geometry.radius_metres(0.5) == pytest.approx(25.4, abs=0.5)


# --- the tool -----------------------------------------------------------------------

def _ctx():
    return agent_tools.Context(user_id="farmer-1", phone="", language="te", channel="phone")


def _tool(name):
    registry = getattr(agent_tools, "REGISTRY", None) or getattr(agent_tools, "TOOLS", None)
    return registry[name]


def test_register_land_is_a_confirmed_write():
    tool = _tool("register_land")
    assert tool.writes is True
    assert tool.confirm, "a write with no spoken confirmation can happen without the farmer agreeing"


def test_register_land_can_be_used_on_a_call():
    assert "phone" in _tool("register_land").channels


def test_the_confirmation_is_spoken_in_every_language():
    tool = _tool("register_land")
    for language in ("te", "hi", "ta", "kn"):
        assert language in tool.confirm_in
        assert "{survey_number}" in tool.confirm_in[language]
        assert "{acres}" in tool.confirm_in[language]


def test_a_size_nobody_said_is_not_saved():
    answer = agent_tools._register_land(_ctx(), {"village": "Kolakaluru", "survey_number": "50"})
    assert "error" in answer
    assert "saved" not in answer


@pytest.mark.parametrize("acres", ["", None, "lots", 0.0, 900.0])
def test_a_bad_acreage_never_reaches_the_database(acres):
    answer = agent_tools._register_land(
        _ctx(), {"village": "Kolakaluru", "survey_number": "50", "acres": acres})
    assert answer.get("saved") is not True


def test_a_village_that_is_not_on_the_map_is_not_guessed():
    answer = agent_tools._register_land(
        _ctx(), {"village": "Nowhereville", "survey_number": "1", "acres": 1.0})
    assert "error" in answer and answer.get("saved") is not True


def test_the_result_tells_the_agent_the_place_is_approximate():
    """The whole safety of this feature rests on the farmer being told. If the note stops saying
    so, the app starts presenting a guessed circle as his field."""
    source = agent_tools._register_land.__doc__ or ""
    assert "approximation" in source or "approximate" in source
    tool = _tool("register_land")
    assert "approximate" in tool.description


@pytest.fixture
def farm(monkeypatch):
    """One village on the map and an empty list of farms, all in memory."""
    farms = []
    place = {"lat": 16.5, "lon": 81.9, "village": "Mosalipalli", "mandal": "Ambajipeta", "district": "East Godavari"}
    monkeypatch.setattr(agent_tools, "_village_point", lambda *a: dict(place))
    monkeypatch.setattr(agent_tools.field_store, "list_fields", lambda u: farms)

    def save(**k):
        farms.append({"field_id": f"f{len(farms)}", "name": k["name"], "acreage": k["acreage"], "land": {}})
        return farms[-1]
    monkeypatch.setattr(agent_tools.field_store, "save_field", save)
    monkeypatch.setattr(agent_tools.field_store, "set_land", lambda f, u, land: farms[-1].update(land=land))
    monkeypatch.setattr(agent_tools.field_store, "update_field", lambda f, u, new: farms[int(f[1:])].update(new))
    return farms


def test_the_same_land_is_never_saved_twice(farm):
    said = {"village": "Mosalipalli", "survey_number": "79", "acres": 0.5, "name": "one acre"}
    agent_tools._register_land(_ctx(), said)
    again = agent_tools._register_land(_ctx(), {**said, "acres": 1})
    assert len(farm) == 1 and farm[0]["acreage"] == 1 and farm[0]["name"] == "Mosalipalli" and again["already_there"]
    agent_tools._register_land(_ctx(), {**said, "survey_number": "80"})
    assert len(farm) == 2


def test_the_chat_remembers_that_the_farm_was_saved(farm, monkeypatch):
    from app.services import web_agent_service as mod

    async def no_model(*a, **k):
        raise mod.ModelUnavailable("off")
    monkeypatch.setattr(mod, "chat", no_model)
    agent = mod.WebAgentService()
    session = agent.start({"user_id": "farmer-1"}, "en")
    session.pending_write = mod.PendingWrite("register_land", {"village": "Mosalipalli", "survey_number": "79", "acres": 1}, "Shall I?")
    assert asyncio.run(agent.turn(session, "yes"))["outcome"] == "written"
    assert [m["content"] for m in session.messages] == ["yes", "Saved."] and "do not offer to save it again" in session.profile


@needs_db
def test_the_same_land_is_found_in_the_real_table(monkeypatch):
    """The list once left the survey number out, so a check on made-up farms passed and the real one could not."""
    from app.data.user_store import create_user
    user = create_user(phone="9000000018", name="T", password_hash="x", preferred_language="en", crop_type="Paddy (Rice)", crop_mode="paddy")["user_id"]
    monkeypatch.setattr(agent_tools, "_village_point", lambda *a: {"lat": 16.5, "lon": 81.9, "village": "Mosalipalli", "mandal": "Ambajipeta", "district": "East Godavari"})
    context = agent_tools.Context(user_id=user, phone="9000000018", language="en", channel="web")
    for acres in (0.5, 1):
        agent_tools._register_land(context, {"village": "Mosalipalli", "survey_number": "79", "acres": acres})
    farms = agent_tools.field_store.list_fields(user)
    assert len(farms) == 1 and farms[0]["acreage"] == 1 and farms[0]["land"]["survey_no"] == "79"
