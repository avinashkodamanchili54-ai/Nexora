"""The web agent's safety rules, with the model stubbed so the checks are what is being tested.

Every test here answers one question: can a farmer be told, or have done to their records,
something nobody approved? The model is replaced by a script of replies, so a passing test means
the code refused it, not that the model happened not to try.
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers.auth import _get_current_user
from app.services import web_agent_service as mod
from app.services.gemini_agent import AgentMessage, FunctionCall, ModelUnavailable, ToolCall
from app.services.web_agent_service import WebAgentService

client = TestClient(app)


def _call(tool, /, **args) -> ToolCall:
    """A tool call as the model would make it. Positional-only, so a tool argument of its own
    called 'name' (save_field has one) does not collide with this parameter."""
    return ToolCall(id=f"call_{tool}", function=FunctionCall(name=tool, arguments=json.dumps(args)))


@pytest.fixture
def agent(monkeypatch):
    """A fresh agent whose model says whatever the test queues up."""
    service = WebAgentService()
    scripted: list = []
    asked: list = []

    async def fake_chat(system, messages, tools=None, must_use=""):
        asked.append({"system": system, "messages": list(messages), "tools": tools,
                      "must_use": must_use})
        if not scripted:
            return AgentMessage(content="Nothing more to say.")
        nxt = scripted.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(mod, "chat", fake_chat)
    monkeypatch.setattr(mod, "_audit", lambda *a, **k: None)   # the audit has its own test
    service.scripted, service.asked = scripted, asked
    return service


def _session(service, language="en"):
    return service.start({"user_id": "farmer-1", "phone": "9000000001", "name": "T"}, language)


def _turn(service, session, text):
    return asyncio.run(service.turn(session, text))


# --- the model is not consulted at all for an emergency -------------------------------

@pytest.mark.parametrize("text, outcome", [
    ("my brother drank pesticide", "poisoning"),
    ("I want to end my life", "self_harm"),
])
def test_an_emergency_never_reaches_the_model(agent, text, outcome):
    session = _session(agent)
    agent.scripted.append(AgentMessage(content="here is some crop advice"))
    result = _turn(agent, session, text)
    assert result["outcome"] == outcome
    assert "112" in result["reply"]
    assert agent.asked == [], "the model was called for an emergency"


def test_the_emergency_reply_is_in_the_farmers_language(agent):
    session = _session(agent, "te")
    result = _turn(agent, session, "పురుగుల మందు తాగాడు")
    assert result["outcome"] == "poisoning"
    assert "112" in result["reply"] and any("\u0c00" <= c <= "\u0c7f" for c in result["reply"])


# --- nothing is written without a spoken yes ------------------------------------------

def test_a_write_is_only_asked_about_first(agent, monkeypatch):
    """The tool must not run on the turn the model asks for it."""
    ran = []
    monkeypatch.setattr(mod.agent_tools, "run",
                        lambda tool, ctx, args: _never(ran, tool, ctx, args))
    session = _session(agent)
    agent.scripted.append(AgentMessage(tool_calls=[_call("save_field", name="north", crop="Paddy")]))
    result = _turn(agent, session, "save my north field, paddy")
    assert result["outcome"] == "confirm"
    assert result["confirm"].endswith("?")
    assert ran == [], "the write ran before the farmer agreed"
    assert session.pending_write is not None


async def _never(ran, tool, ctx, args):
    ran.append(tool.name)
    return {"saved": True}


def test_a_no_cancels_and_writes_nothing(agent, monkeypatch):
    ran = []
    monkeypatch.setattr(mod.agent_tools, "run", lambda t, c, a: _never(ran, t, c, a))
    session = _session(agent)
    agent.scripted.append(AgentMessage(tool_calls=[_call("save_field", name="north", crop="Paddy")]))
    _turn(agent, session, "save my north field")

    result = _turn(agent, session, "no, don't")
    assert result["outcome"] == "cancelled"
    assert ran == []
    assert session.pending_write is None


def test_a_yes_runs_the_write_that_was_asked_about(agent, monkeypatch):
    ran = []

    async def record(tool, ctx, args):
        ran.append((tool.name, args))
        return {"saved": True, "field_id": "f1", "name": "north"}

    monkeypatch.setattr(mod.agent_tools, "run", record)
    session = _session(agent)
    agent.scripted.append(AgentMessage(tool_calls=[_call("save_field", name="north", crop="Paddy")]))
    _turn(agent, session, "save my north field")
    agent.scripted.append(AgentMessage(content="Your north field is saved."))

    result = _turn(agent, session, "yes")
    assert result["outcome"] == "written"
    assert [name for name, _ in ran] == ["save_field"]
    assert ran[0][1] == {"name": "north", "crop": "Paddy"}, "different arguments than were agreed"


def test_a_half_heard_answer_asks_again_instead_of_writing(agent, monkeypatch):
    """'maybe' is not a yes. A misheard word must never be taken as agreement."""
    ran = []
    monkeypatch.setattr(mod.agent_tools, "run", lambda t, c, a: _never(ran, t, c, a))
    session = _session(agent)
    agent.scripted.append(AgentMessage(tool_calls=[_call("save_field", name="north", crop="Paddy")]))
    _turn(agent, session, "save my north field")

    result = _turn(agent, session, "hmm maybe later I think")
    assert result["outcome"] == "confirm"
    assert ran == []
    assert session.pending_write is not None, "the question was dropped"


# --- the reply checks ------------------------------------------------------------------

def test_an_invented_number_is_not_spoken(agent):
    """No tool supplied 31 degrees, so it must not reach the farmer."""
    session = _session(agent)
    agent.scripted += [AgentMessage(content="It will be 31 degrees tomorrow."),
                       AgentMessage(content="I do not have tomorrow's temperature.")]
    result = _turn(agent, session, "what is the weather")
    assert "31" not in result["reply"]
    assert result["reply"] == "I do not have tomorrow's temperature."


def test_a_chemical_dose_is_replaced_by_the_call_centre(agent):
    session = _session(agent)
    agent.scripted += [AgentMessage(content="Spray mancozeb 2 g per litre."),
                       AgentMessage(content="Use carbendazim 1 ml per litre.")]
    result = _turn(agent, session, "what should I spray")
    assert result["outcome"] == "chemical"
    assert "1800-180-1551" in result["reply"]
    assert "mancozeb" not in result["reply"].lower()


def test_the_model_asking_for_help_is_treated_as_an_emergency(agent):
    """The word lists miss things the model understands, so its own marker is honoured."""
    session = _session(agent)
    agent.scripted.append(AgentMessage(content="[POISONING]"))
    result = _turn(agent, session, "he is foaming at the mouth after the field work")
    assert result["outcome"] == "poisoning" and "112" in result["reply"]


def test_the_model_being_unreachable_says_so(agent):
    session = _session(agent)
    agent.scripted.append(ModelUnavailable("rate_limited"))
    result = _turn(agent, session, "how is my crop")
    assert result["outcome"] == "unavailable"
    assert result["reply"] and "error" not in result["reply"].lower()


# --- the tool loop -----------------------------------------------------------------------

def test_the_tool_loop_stops(agent, monkeypatch):
    """A model that only ever calls tools must still end the turn."""
    async def always(tool, ctx, args):
        return {"ok": True}

    monkeypatch.setattr(mod.agent_tools, "run", always)
    session = _session(agent)
    for _ in range(10):
        agent.scripted.append(AgentMessage(tool_calls=[_call("get_scan_history")]))
    _turn(agent, session, "what did my scans say")
    # At most one model call per tool round, plus the final one with no tools, plus the single
    # retry. A model stuck in a tool loop must not cost a farmer's turn eight calls.
    assert len(agent.asked) <= mod.MAX_TOOL_ROUNDS + 2


@pytest.mark.parametrize("language", ["te", "hi", "ta", "kn"])
def test_the_framing_guidance_is_spoken_in_the_farmers_language(agent, monkeypatch, language):
    """It is read aloud while the farmer holds up the phone, so English is no use to most of them.
    The tool names the sentence; the words come from the agent, in their language."""
    async def opened(tool, ctx, args):
        return {"opening": "camera", "say_key": "framing"}

    monkeypatch.setattr(mod.agent_tools, "run", opened)
    session = _session(agent, language)
    result = _turn(agent, session, "check my crop")
    assert result["outcome"] == "action"
    assert result["reply"] == mod.TEXT["framing"][language]
    assert result["reply"] != mod.TEXT["framing"]["en"]


def test_a_chemical_question_is_not_answered_with_a_camera(agent, monkeypatch):
    """A farmer asking which medicine to use is asking a chemical question. Opening the camera
    would answer something they did not ask, so the scan is not forced for those."""
    async def ran(tool, ctx, args):
        return {"ok": True}

    monkeypatch.setattr(mod.agent_tools, "run", ran)
    session = _session(agent)
    agent.scripted.append(AgentMessage(content="Please call the Kisan Call Centre on 1800-180-1551."))
    _turn(agent, session, "how much mancozeb per litre for these spots")
    assert len(agent.asked) == 1 and session.awaiting_action == "", "the camera was opened for a chemical question"


def test_a_description_of_symptoms_forces_a_photo(agent, monkeypatch):
    """The model must not name a disease from words, so it is not even asked: the photo card opens at once."""
    async def opened(tool, ctx, args):
        return {"opening": "camera", "say_key": "framing"}

    monkeypatch.setattr(mod.agent_tools, "run", opened)
    session = _session(agent)
    result = _turn(agent, session, "there are brown spots on my leaves")
    assert agent.asked == []
    assert result["outcome"] == "action"
    assert result["action"]["kind"] == "open_camera"


# --- client actions -------------------------------------------------------------------

def test_the_browsers_result_finishes_the_turn(agent, monkeypatch):
    async def opened(tool, ctx, args):
        return {"opening": "camera", "say_key": "framing"}

    monkeypatch.setattr(mod.agent_tools, "run", opened)
    session = _session(agent)
    paused = _turn(agent, session, "check my crop")
    assert session.awaiting_action == paused["action"]["tool_call_id"]

    agent.scripted.append(AgentMessage(content="The photo shows brown spot, with high confidence."))
    done = asyncio.run(agent.resume_action(
        session, paused["action"]["tool_call_id"],
        {"disease_name": "Brown Spot", "confidence": 0.91}))
    assert done["outcome"] == "answered"
    assert "brown spot" in done["reply"].lower()
    assert session.awaiting_action == ""


def test_a_result_for_an_action_that_was_not_asked_for_is_ignored(agent):
    """Otherwise anything posting to /action-result could inject a tool result into the turn."""
    session = _session(agent)
    result = asyncio.run(agent.resume_action(session, "call_made_up", {"disease_name": "Blast"}))
    assert result["outcome"] == "ignored"
    assert result["reply"] == ""


def test_a_refused_photo_is_explained_rather_than_diagnosed(agent, monkeypatch):
    """A photo the capture gate turned away must come back as a retake, never as a disease."""
    async def opened(tool, ctx, args):
        return {"opening": "camera", "say_key": "framing"}

    monkeypatch.setattr(mod.agent_tools, "run", opened)
    session = _session(agent)
    paused = _turn(agent, session, "check my crop")

    agent.scripted.append(AgentMessage(
        content="I could not read that photo. Please take it closer, so the leaf fills the screen."))
    done = asyncio.run(agent.resume_action(
        session, paused["action"]["tool_call_id"],
        {"refused": True, "reason": "not_crop",
         "message": "Point the camera at the crop leaf itself."}))
    assert done["outcome"] == "answered"
    assert "closer" in done["reply"].lower()


# --- sessions belong to one farmer ------------------------------------------------------

def test_another_farmer_cannot_use_this_conversation(agent):
    session = _session(agent)
    assert agent.get(session.session_id, "farmer-2") is None
    assert agent.get(session.session_id, "farmer-1") is not None


def test_an_expired_conversation_is_gone(agent, monkeypatch):
    session = _session(agent)
    session.touched -= mod.SESSION_SECONDS + 1
    assert agent.get(session.session_id, "farmer-1") is None


def test_a_conversation_cannot_run_forever(agent):
    session = _session(agent)
    session.turns = mod.MAX_TURNS_PER_SESSION
    assert _turn(agent, session, "hello")["outcome"] == "unavailable"


# --- the audit trail --------------------------------------------------------------------

def test_every_tool_call_is_recorded(signed_in, _rolled_back_database, monkeypatch):
    """An agent that can change records is only safe to run if what it did can be read back.

    This writes through the real _audit, not a stub, because the thing most likely to go wrong is
    the SQL itself - and it did: the first version used '?' placeholders, which this table's
    connection does not rewrite, so every row was silently dropped with a logged warning.
    """
    run = _rolled_back_database
    if run is None:
        pytest.skip("no database reachable")

    service = WebAgentService()
    scripted = [AgentMessage(tool_calls=[_call("get_scan_history")]),
                AgentMessage(content="You have no scans yet.")]

    async def fake_chat(system, messages, tools=None, must_use=""):
        return scripted.pop(0) if scripted else AgentMessage(content="done")

    monkeypatch.setattr(mod, "chat", fake_chat)
    session = service.start({"user_id": "farmer-1", "phone": "9000000001", "name": "T"}, "en")
    asyncio.run(service.turn(session, "what did my scans say"))

    mod.audits_done()
    rows = run("""SELECT tool, writes, confirmed, outcome FROM public.agent_actions
                  WHERE session_id = %s ORDER BY id""", session.session_id)
    assert [r["tool"] for r in rows] == ["get_scan_history"]
    assert rows[0]["writes"] is False
    assert rows[0]["confirmed"] is None      # a read was not agreed to; it was just a read
    assert rows[0]["outcome"] in ("ok", "error")


def test_a_cancelled_write_is_recorded_as_cancelled(signed_in, _rolled_back_database, monkeypatch):
    """A farmer's no has to be visible afterwards, not just absent."""
    run = _rolled_back_database
    if run is None:
        pytest.skip("no database reachable")

    service = WebAgentService()
    scripted = [AgentMessage(tool_calls=[_call("save_field", name="north", crop="Paddy")])]

    async def fake_chat(system, messages, tools=None, must_use=""):
        return scripted.pop(0) if scripted else AgentMessage(content="Alright.")

    monkeypatch.setattr(mod, "chat", fake_chat)
    session = service.start({"user_id": "farmer-1", "phone": "9000000001", "name": "T"}, "en")
    asyncio.run(service.turn(session, "save my north field"))
    asyncio.run(service.turn(session, "no"))

    mod.audits_done()
    rows = run("""SELECT tool, writes, confirmed, outcome FROM public.agent_actions
                  WHERE session_id = %s ORDER BY id""", session.session_id)
    assert [r["outcome"] for r in rows] == ["ok", "cancelled"]
    assert rows[-1]["confirmed"] is False
    assert all(r["writes"] for r in rows)
    # And nothing was actually saved.
    assert run("SELECT 1 FROM public.fields WHERE user_id = 'farmer-1'") == []


# --- what the endpoints report ------------------------------------------------------------

@pytest.mark.parametrize("language", ["te", "hi", "ta", "kn", "en"])
def test_every_language_the_agent_offers_is_language_checked(signed_in, language):
    """A language the agent speaks but cannot check would let a reply in the wrong script through.
    If a sixth language is ever added without a script pattern, this fails rather than shipping."""
    started = client.post("/api/agent/start", json={"language": language}).json()
    assert started["language_checked"] is True, f"{language} has no script check"


def test_the_agent_needs_a_login():
    app.dependency_overrides.pop(_get_current_user, None)
    assert client.post("/api/agent/start", json={"language": "en"}).status_code in (401, 403)


# --- speed and automation -------------------------------------------------------------------

def test_lookups_run_together(agent, monkeypatch):
    running, most = 0, 0

    async def slow(tool, ctx, args):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.02)
        running -= 1
        return {"from": tool.name}

    monkeypatch.setattr(mod.agent_tools, "run", slow)
    agent.scripted += [AgentMessage(tool_calls=[_call("get_weather", place="Guntur"), _call("get_my_fields"), _call("get_outbreaks")]),
                       AgentMessage(content="All is well.")]
    assert _turn(agent, _session(agent), "tell me about today")["reply"] == "All is well."
    assert most == 3
    answers = [m for m in agent.asked[1]["messages"] if m["role"] == "tool"]
    assert [(m["tool_call_id"], json.loads(m["content"])["from"]) for m in answers] == [
        (f"call_{n}", n) for n in ("get_weather", "get_my_fields", "get_outbreaks")]


@pytest.mark.parametrize("text, photo", [
    ("detect the photo", True), ("check my crop", True), ("why are my leaves yellow", True),
    ("నా పంటను చూడండి", True), ("ఫోటో తీసి చూడు", True), ("मेरी फसल की जाँच करो", True),
    ("என் பயிரைப் பார்க்கவும்", True), ("ನನ್ನ ಬೆಳೆ ನೋಡಿ", True),
    ("how do I prevent blast disease in paddy", False), ("వరిలో అగ్గి తెగులు ఎలా నివారించాలి", False),
    ("what did my last photo say", False), ("when should I sow chilli", False), ("what is the weather today", False),
])
def test_when_a_photo_is_asked_for(text, photo):
    assert mod.needs_photo(text) is photo


def test_a_photo_result_brings_guides_and_weather_but_no_products(agent, monkeypatch):
    seen = {}

    def gather(guidance, farm, sure):
        seen.update(farm=farm, sure=sure)
        return {"weather": {"available": True, "now": {"humidity_percent": 81}}, "products": [{"text": "SECRET"}],
                "passages": [{"text": "Drain the field."}, {"text": "Spray mancozeb 2 g per litre."}]}

    monkeypatch.setattr(mod.evidence_service, "gather", gather)
    session = agent.start({"user_id": "farmer-1", "farm_profile": {"location": "Guntur"}}, "en")
    card = _turn(agent, session, "check my crop")
    agent.scripted.append(AgentMessage(content="It looks like brown spot. Humidity is 81."))
    done = asyncio.run(agent.resume_action(session, card["action"]["tool_call_id"],
                                           {"diagnosed": True, "disease_id": "brown_spot", "low_confidence": True}))
    told = agent.asked[0]["messages"][-1]["content"]
    assert done["outcome"] == "answered" and seen == {"farm": {"location": "Guntur"}, "sure": False}
    assert '"sure": false' in told and "Drain the field" in told and "SECRET" not in told and "mancozeb" not in told


def test_an_expert_is_asked_only_after_a_yes(agent, monkeypatch):
    sent = []
    monkeypatch.setattr(mod.agent_tools.case_store, "create", lambda **k: sent.append(k) or "123456")
    session = _session(agent)
    agent.scripted.append(AgentMessage(tool_calls=[_call("ask_expert", crop="Paddy", symptoms="brown marks on leaves for a week")]))
    asked = _turn(agent, session, "please ask an expert")
    assert asked["outcome"] == "confirm" and "share" in asked["confirm"] and sent == []
    agent.scripted.append(AgentMessage(content="Sent. Your case number is 123456."))
    assert "123456" in _turn(agent, session, "yes")["reply"]
    assert sent[0]["user_id"] == "farmer-1" and sent[0]["language"] == "en"


@pytest.mark.parametrize("gemini, expected", [("fast", "gemini"), ("slow", "sarvam"), ("fails", "sarvam")])
def test_the_second_model_steps_in_only_when_needed(monkeypatch, gemini, expected):
    from app.services import agent_model
    used = []

    async def first(*_):
        used.append("gemini")
        if gemini == "fails":
            raise ModelUnavailable("rate_limited")
        await asyncio.sleep(1 if gemini == "slow" else 0)
        return AgentMessage(content="gemini")

    async def second(*_):
        used.append("sarvam")
        return AgentMessage(content="sarvam")

    monkeypatch.setattr(agent_model, "PATIENCE", 0.05)
    monkeypatch.setattr(agent_model, "_order", lambda: [
        agent_model.SimpleNamespace(name="gemini", ask=first), agent_model.SimpleNamespace(name="sarvam", ask=second)])
    assert asyncio.run(agent_model.chat("", [])).content == expected
    assert used == (["gemini"] if gemini == "fast" else ["gemini", "sarvam"])


def test_a_turn_needs_a_real_token():
    assert client.post("/api/agent/abc/turn", json={"text": "hi"}).status_code == 401
    assert client.post("/api/agent/abc/turn", json={"text": "hi"}, headers={"Authorization": "Bearer made-up"}).status_code == 401


def test_a_farmer_telling_an_expert_the_problem_is_not_cut_off_by_the_camera(agent):
    session = _session(agent)
    agent.scripted += [AgentMessage(content="What is the problem?"), AgentMessage(content="How old is the crop?")]
    _turn(agent, session, "I want to ask an expert")
    assert _turn(agent, session, "brown spots on my leaves for a week")["outcome"] == "answered"
    assert _turn(agent, session, "check my crop photo")["outcome"] == "action"


def test_a_conversation_survives_a_restart(agent, monkeypatch):
    first = mod.WebAgentService()
    session = first.start({"user_id": "u1"}, "te")
    session.messages.append({"role": "user", "content": "నా పంట వరి"})
    session.pending_write = mod.PendingWrite("save_field", {"crop": "Paddy"}, "సేవ్ చేయనా?")
    first.keep()
    mod._CHATS.submit(lambda: None).result()
    again = mod.WebAgentService()                       # the server has restarted
    back = again.get(session.session_id, "u1")
    assert back.messages == session.messages and back.pending_write == session.pending_write
    assert again.get(session.session_id, "someone else") is None
    assert mod.CHATS_FILE.stat().st_mode & 0o077 == 0   # nobody else on the computer can read it
    again.end(session.session_id, "u1")
    mod._CHATS.submit(lambda: None).result()
    assert mod.WebAgentService().get(session.session_id, "u1") is None


def test_an_old_or_broken_chat_file_starts_empty():
    mod.CHATS_FILE.write_text('[{"unknown": 1}]')
    assert mod.WebAgentService().get("x", "u1") is None
