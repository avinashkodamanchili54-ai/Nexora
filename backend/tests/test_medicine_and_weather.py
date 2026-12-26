# -*- coding: utf-8 -*-
"""Medicines come only from the register, word for word. Weather has a second source and knows the farmer's own land."""
import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from conftest import needs_db

from app.services import agent_tools, call_tools, medicine_answer as med
from app.services.weather_service import BACKUP_SOURCE, _from_met_norway, weather_service


@pytest.fixture
def register(tmp_path, monkeypatch):
    path = tmp_path / "knowledge.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE pesticide_uses (category, product, crop, target, ai_dose, product_dose, waiting_days, page, reliable, water)")
    db.executemany("INSERT INTO pesticide_uses VALUES (?,?,?,?,?,?,?,?,?,'500 – 1000')", [
        ("insecticide", "Acetamiprid 20 % SP", "Chilli", "Thrips", "10 – 20", "50 – 100", "03", 1, 1),
        ("insecticide", "Wrongium 10 % EC", "Chilli", "Thrips", "50", "9000", "5", 1, 1),       # does not agree with itself
        ("insecticide", "Unreadium 10 % EC", "Chilli", "Thrips", "50", "500", "5", 1, 0),
        ("insecticide", "Monocrotophos 36 % SL", "Chilli", "Thrips", "360", "1000", "5", 1, 1),  # restricted
        ("insecticide", "Moth 10 % EC", "Maize", "Tobacco caterpillar (Spodoptera litura)", "50", "500", "5", 1, 1)])
    db.commit()
    db.close()
    monkeypatch.setattr(med, "connect", lambda _path: sqlite3.connect(path))


@pytest.mark.parametrize("row, dose", [
    (("Acephate 95 % SG", "790", "750"), ("790", "g")), (("Mancozeb 75% WP", "1.5-2kg", "1.125-1.5 kg"), ("1.5-2", "kg")),
    (("Hexaconazole 5.0% + Validamycin 2.50% SC", "1000", "50+25"), ("1000", "ml")),
    (("Thiophanate Methyl 70%WP", "715 715 715", "500 500 500"), ("", "")),     # three rows run together
    (("Chlorantraniliprole 00.40 % GR", "12.5", "50"), ("", "")),               # kilograms, but not printed as such
    (("Hexaconazole 5% SC", "0.2%or (200ml/100 lt. water)", "0.01%"), ("", "")), (("Zineb 75%WP", "", ""), ("", ""))])
def test_a_dose_is_spoken_only_when_the_row_agrees_with_itself(row, dose):
    assert med._confirmed_dose(*row) == dose


def test_only_safe_register_rows_are_spoken(register):
    said = med.look_up("chilli", "thrips")["say"]
    assert "50-100 grams per hectare" in said and "Do not harvest for 3 days" in said
    assert "Wrongium 10 % EC: take the dose from the label" in said and "9000" not in said
    assert "Unreadium" not in said and "Monocrotophos" not in said


@pytest.mark.parametrize("language", ["en", "te", "hi", "ta", "kn"])
def test_every_language_has_every_sentence(register, language):
    assert med.TEXT[language].keys() == med.TEXT["en"].keys()
    assert "50-100" in med.look_up("chilli", "thrips", language)["say"]


@pytest.mark.parametrize("text", [
    "రేపు మిరపలో తామర పురుగుకు మందు కొట్టొచ్చా", "Can I mix two medicines for thrips in chilli", "how to stop thrips in chilli without chemicals",
    "which medicine should I use", "chilli has thrips", "నిమ్మలో గజ్జి తెగులుకు మందు"])
def test_other_questions_go_to_the_agent(register, text):
    assert med.straight_answer(text, [], "en") is None


def test_the_crop_is_remembered_but_an_old_pest_is_not_given_to_a_new_problem(register):
    before = [{"role": "user", "content": "my chilli has thrips"}, {"role": "assistant", "content": "Use sticky traps."}]
    assert "Acetamiprid" in med.straight_answer("which medicine?", before, "en")
    assert med.straight_answer("what medicine for the canker on my lemon tree", before, "en") is None
    assert med.straight_answer("what medicine for the strange purple dust on it", before, "en") is None


def test_a_similar_pest_is_not_used(register):
    assert "Moth" not in med.look_up("maize", "fall armyworm")["say"]


def test_leaf_curl_asks_which_insect_and_then_answers(register):
    asked = med.straight_answer("medicine for leaf curl in chilli", [], "en")
    assert asked == med.TEXT["en"]["curl"]
    talk = [{"role": "user", "content": "medicine for leaf curl in chilli"}, {"role": "assistant", "content": asked}]
    assert "Acetamiprid" in med.straight_answer("thrips", talk, "en")


# --- weather ---------------------------------------------------------------

def _met(hours=72):
    start = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return {"properties": {"timeseries": [
        {"time": (start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ"), "data": {
            "instant": {"details": {"air_temperature": 28.0, "relative_humidity": 60.0, "wind_speed": 5.0}},
            "next_1_hours": {"details": {"precipitation_amount": 0.5}}, "next_6_hours": {"details": {"precipitation_amount": 3.0}}}}
        for h in range(hours)]}}


def test_the_second_source_is_read_in_the_same_units():
    got = _from_met_norway(_met())
    assert got["daily"]["wind_speed_10m_max"][1] == pytest.approx(18.0)      # 5 m/s
    assert got["daily"]["precipitation_sum"][1] == pytest.approx(12.0)       # 24 hours, not counted twice
    assert _from_met_norway(None) is None and _from_met_norway({}) is None


def test_weather_still_works_when_the_first_source_is_used_up(monkeypatch):
    monkeypatch.setattr(weather_service, "_fetch_json", lambda url, timeout=5.0: _met() if "met.no" in url else None)
    alert = weather_service.get_alert(location="My farm", lat=16.625302, lon=81.969253)
    assert alert.available and alert.source == BACKUP_SOURCE and alert.temperature_c == 28.0


def test_a_used_up_source_is_left_alone(monkeypatch):
    import urllib.error
    import urllib.request
    asked = []

    def refuse(req, timeout):
        asked.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 429, "limit", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert weather_service._fetch_json("https://api.open-meteo.com/a") is None
    assert weather_service._fetch_json("https://api.open-meteo.com/b") is None and len(asked) == 1


def test_weather_uses_the_farmers_own_land(monkeypatch):
    fields = [{"name": "Old", "center_lat": None, "center_lon": None, "boundary": [], "created_at": "2026-12-25", "land": None},
              {"name": "Mosalipalli", "center_lat": 16.6253, "center_lon": 81.9692, "boundary": [], "created_at": "2026-12-24", "land": {"mandal": "Ambajipeta"}}]
    monkeypatch.setattr(agent_tools.field_store, "list_fields", lambda user_id: fields if user_id == "me" else [])
    seen = []
    real = weather_service.get_alert
    monkeypatch.setattr(weather_service, "_fetch_json", lambda url, timeout=5.0: _met() if "met.no" in url else None)
    monkeypatch.setattr(weather_service, "get_alert", lambda **k: seen.append(k) or real(**k))
    farm = agent_tools.farm_point("me")
    for said in ({}, {"place": "Ambajipeta, Andhra Pradesh"}):
        assert json.loads(asyncio.run(call_tools.run("get_weather", json.dumps(said), farm=farm)))["place"] == "Mosalipalli"
    assert seen[0]["lat"] == 16.6253
    assert agent_tools.farm_point("someone else") is None and agent_tools.farm_point("") is None
    assert "map" in json.loads(asyncio.run(call_tools.run("get_weather", "{}")))["error"]


def test_the_web_agents_weather_tool_uses_the_land_too(monkeypatch):
    monkeypatch.setattr(agent_tools.field_store, "list_fields", lambda user_id: [
        {"name": "Mosalipalli", "center_lat": 16.6253, "center_lon": 81.9692, "boundary": [], "created_at": "x", "land": None}])
    monkeypatch.setattr(weather_service, "_fetch_json", lambda url, timeout=5.0: _met() if "met.no" in url else None)
    monkeypatch.setattr(agent_tools, "_weather", {})
    got = asyncio.run(agent_tools.run(agent_tools.get("get_weather", "web"), agent_tools.Context(user_id="me"), {}))
    assert got["place"] == "Mosalipalli"


PASSAGE = '{"passages": [{"text": "Spray Mancozeb 75 WP @ 2.5 g/litre of water. Apply 50 kg urea per acre."}]}'


@pytest.mark.parametrize("reply, fine", [
    ("Spray Mancozeb 2.5 g per litre of water.", True), ("వరిలో Mancozeb 2.5 గ్రాములు ఒక లీటరు నీటికి కలపండి.", True), ("ఎకరానికి 50 కిలోల యూరియా వేయండి.", True),
    ("Spray Mancozeb 5 g per litre of water.", False), ("Spray Mancozeb 2.5 ml per litre of water.", False), ("Spray Carbendazim 2.5 g per litre.", False),
    ("మాంకోజెబ్ రెండున్నర గ్రాములు ఒక లీటరు నీటిలో కలపండి.", True), ("మాంకోజెబ్ మూడు గ్రాములు లీటరు నీటిలో కలపండి.", False),
    ("కార్బోఫ్యూరాన్ 2.5 గ్రాములు కలపండి.", False), ("కాపర్ ఆక్సిక్లోరైడ్ 2.5 గ్రాములు కలపండి.", False),
    ("Apply 50 kg urea per hectare.", False), ("Spray Monocrotophos 2.5 g per litre.", False)])
def test_a_medicine_is_spoken_only_as_the_guide_has_it(reply, fine):
    from app.services.call_safety import copied_from
    assert copied_from(reply, [PASSAGE]) is fine and not copied_from(reply, [])


def test_the_farmers_own_words_do_not_back_a_dose():
    from app.services.call_agent_service import Session, call_agent_service as agent
    session = Session(user_id="x", language="en", facts=["is Mancozeb 9 g per litre fine"])
    assert agent._check(session, "Yes, Mancozeb 9 g per litre.") == "chemical"
    session.facts.append(PASSAGE)
    assert agent._check(session, "Use Mancozeb 2.5 g per litre.") is None


def test_the_number_to_call_comes_last_and_once(register):
    said = med.with_confirm("Use Mancozeb 2.5 g per litre.", "en")
    assert said.endswith(med.CONFIRM["en"]) and med.with_confirm(said, "en") == said
    assert med.with_confirm("Clean the field.", "en") == "Clean the field."
    assert med.look_up("chilli", "thrips")["say"].endswith(med.CONFIRM["en"])


def test_a_long_answer_is_spoken_in_two_parts_without_losing_a_word():
    from app.routers.vobiz_phone import in_two
    text = "Crop: maize. Problem: armyworm in the field. " + "Chlorantraniliprole 18.50 % SC: 200 ml per hectare. " * 4
    parts = in_two(text.strip())
    assert len(parts) == 2 and " ".join(parts) == text.strip() and in_two("Short answer.") == ["Short answer."]


# --- saving a farm by phone ------------------------------------------------

def _asked(caller="9000000017"):
    from app.services.call_agent_service import CallAgentService, Session
    agent = CallAgentService()
    session = agent._sessions["phone:c1"] = Session(user_id="phone:c1", language="en", caller=caller)
    said, _ = asyncio.run(agent._run_registry_tool(session, "save_field", json.dumps(
        {"name": "North plot", "district": "Guntur", "acreage": 2, "crop": "Chilli"})))
    return agent, session, said


def test_nothing_is_saved_before_a_yes(monkeypatch):
    monkeypatch.setattr(agent_tools.field_store, "save_field", lambda **k: pytest.fail("saved without a yes"))
    agent, session, said = _asked()
    assert "North plot" in said and "Press 1" in said
    assert asyncio.run(agent._finish_write(session, False))["outcome"] == "cancelled"


def test_a_hidden_number_cannot_save():
    agent, session, _ = _asked(caller="")
    assert asyncio.run(agent._finish_write(session, True))["outcome"] == "no_account"


@needs_db
def test_a_caller_without_an_account_can_save_with_key_1():
    from app.data import user_store
    agent, session, _ = _asked()
    assert user_store.get_user("9000000017") is None
    assert "saved" in asyncio.run(agent.phone_key("c1", "en", "1", "9000000017")())
    user = user_store.get_user("9000000017")
    assert [f["name"] for f in agent_tools.field_store.list_fields(user["user_id"])] == ["North plot"]


def test_a_pause_does_not_end_the_question():
    import numpy as np
    from app.services.phone_ear import Ear
    voice = (np.sin(np.arange(8000) * 0.5) * 8000).astype("<i2").tobytes()
    ear = Ear()
    assert ear.feed(voice + bytes(16000 * 5 // 2)) is None      # 2.5 seconds of thinking
    assert ear.feed(voice + bytes(16000 * 51 // 10)) is not None


def test_the_village_is_checked_before_the_yes(monkeypatch):
    from app.services.call_agent_service import CallAgentService, Session
    monkeypatch.setattr(agent_tools.plot_service, "search_village", lambda v: [("Mosalipalli", "Ambajipeta", "Konaseema"), ("Morasalapalle", "Chilamathur", "Sri Sathya Sai")])
    monkeypatch.setattr(agent_tools.plot_service, "find", lambda *a: {"plots": [{"lat": 16.5, "lon": 81.9}]})
    session = Session(user_id="x", language="en", caller="9000000017")
    ask = lambda **k: asyncio.run(CallAgentService()._run_registry_tool(session, "register_land", json.dumps({"village": "Mosalapalli", "survey_number": "388", "acres": 0.5, **k})))
    said, result = ask()
    assert not said and "Mosalipalli" in result and session.pending_write is None      # it asks which village
    said, _ = ask(mandal="Ambajipeta")
    assert "Mosalipalli" in said and session.pending_write["arguments"]["village"] == "Mosalipalli"


def test_a_misprinted_dose_is_not_passed_on():
    from types import SimpleNamespace as NS
    from app.services import call_tools
    keep = lambda text: call_tools._speakable(NS(collection="state_guide", section="Chilli", text="x", full=text), "x")
    assert "2.5 g" in keep("Spray Mancozeb 2.5 g/litre") and "25 g" not in keep("Spray Mancozeb 25 g/litre")
    assert keep("Spray Monocrotophos 1.6 ml/litre") == ""


def test_a_fertiliser_amount_says_per_how_much():
    from app.services.call_safety import copied_from, problem_with
    source = ['{"text": "Apply urea: 0.75 kg before planting and 0.75 kg after 25 days, per acre"}']
    far = "For tomato the guide of the state gives different amounts of urea at different times of the season. Before planting give 0.75 kg."
    assert not copied_from(far, source) and problem_with(far, "en", {"0.75"}, source) == "chemical"
    assert copied_from(far + " That is per acre.", source) and med.with_confirm(far, "en").endswith(med.CONFIRM["en"])


def test_good_sentences_are_kept_when_one_is_not():
    check = lambda s: "chemical" if "9 g" in s else None
    draft = "Cut off the leaves with spots and burn them away from the field. Spray Mancozeb 9 g per litre. Shall I say more?"
    kept = med.sound_part([draft], check, "en")
    assert "burn them" in kept and "9 g" not in kept and kept.endswith(med.CONFIRM["en"])
    assert med.sound_part(["Spray Mancozeb 9 g per litre. Shall I say more?"], check, "en") == ""


def test_registration_is_not_talked_away():
    from app.services.call_agent_service import CallAgentService as Agent, Session
    session = Session(user_id="x", language="te", messages=[{"role": "user", "content": "నా పొలం నమోదు చేయాలి"}, {"role": "user", "content": "సర్వే నంబర్ 388"}])
    assert Agent._land_is_complete(session, "అర ఎకరం") and not Agent._land_is_complete(session, "అవును")
    assert not Agent._land_is_complete(Session(user_id="x", language="te"), "రెండు ఎకరాల వరికి ఎంత విత్తనం")


def test_local_disease_names_become_english():
    from app.services.call_tools import _in_english
    assert _in_english("gajji tegulu") == "canker" and _in_english("గజ్జి తెగులు") == "canker" and _in_english("brown spots") == "brown spots"


@pytest.mark.parametrize("spelling", ["కాపర్ ఆక్సిక్లోరైడ్", "కాపర్ ఆక్సీ క్లోరైడ్", "మంకోజెబ్", "బోర్డో మిశ్రమం"])
def test_every_spelling_is_checked_and_gets_the_number(spelling):
    from app.services.call_safety import problem_with
    reply = f"నిమ్మ చెట్లకు {spelling} నీటిలో కలిపి పిచికారీ చేయండి."
    assert med.with_confirm(reply, "te").endswith(med.CONFIRM["te"])
    if "బోర్డో" not in spelling:
        assert problem_with(reply, "te", set(), []) == "chemical"
