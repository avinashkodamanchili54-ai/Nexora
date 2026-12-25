"""Phone route tests. Sarvam is replaced by a script; no call is placed."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.phone_main import app
from app.routers import phone
from app.services import call_agent_service as agent_module
from app.services.call_agent_service import TEXT, CallAgentService
from app.services.sarvam_service import SarvamUnavailable, sarvam_service
from tests.test_call_agent import say

client = TestClient(app)
SECRET = "t" * 40


@pytest.fixture
def model(monkeypatch):
    replies, seen = [], []

    async def chat(messages, tools=None, must_use=""):
        seen.append([dict(m) for m in messages])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setenv("PHONE_TOOL_SECRET", SECRET)
    monkeypatch.setattr(sarvam_service, "chat", chat)
    monkeypatch.setattr(phone, "call_agent_service", CallAgentService())
    chat.replies, chat.seen = replies, seen
    return chat


def ask(transcript, call_id="c1", token=SECRET, language="Telugu"):
    return client.post("/phone/answer", headers={"Authorization": f"Bearer {token}"},
                       json={"call_id": call_id, "transcript": transcript, "language": language})


def test_only_the_phone_routes_are_public():
    assert set(app.openapi()["paths"]) == {"/phone/answer", "/health", "/twilio/start", "/twilio/answer", "/twilio/wait", "/twilio/audio/{sid}/{name}.mp3", "/vobiz/answer", "/call/{link}"} | {f"/exotel/{{secret}}/{p}" for p in (
        "say", "key", "heard", "wait", "ready", "audio/{name}.mp3")}
    assert client.post("/api/auth/login").status_code == client.get("/docs").status_code == 404


@pytest.mark.parametrize("token", ["", "wrong", SECRET + "x"])
def test_wrong_token_is_refused(model, token):
    assert ask("User: hello", token=token).status_code == 401 and not model.seen


@pytest.mark.parametrize("secret", ["", "short"])
def test_refuses_to_run_without_a_real_secret(model, monkeypatch, secret):
    monkeypatch.setenv("PHONE_TOOL_SECRET", secret)
    assert ask("User: hello", token=secret).status_code == 503


@pytest.mark.parametrize("transcript", [
    "Agent: నమస్తే\nUser: వరి గురించి చెప్పు\nనీళ్ళు ఎప్పుడు పెట్టాలి",
    [{"role": "assistant", "content": "నమస్తే"}, {"role": "user", "content": "వరి గురించి చెప్పు"}, {"role": "user", "content": "నీళ్ళు ఎప్పుడు పెట్టాలి"}],
    json.dumps([{"speaker": "Agent", "text": "నమస్తే"}, {"speaker": "User", "text": "వరి గురించి చెప్పు నీళ్ళు ఎప్పుడు పెట్టాలి"}], ensure_ascii=False),
    {"messages": [{"role": "user", "content": "వరి గురించి చెప్పు నీళ్ళు ఎప్పుడు పెట్టాలి"}, {"role": "assistant", "content": "ఒక్క నిమిషం"}]},
])
def test_finds_the_farmers_last_words(transcript):
    assert phone.last_question(transcript) == "వరి గురించి చెప్పు నీళ్ళు ఎప్పుడు పెట్టాలి"


def test_old_questions_are_not_asked_again():
    assert phone.last_question("User: first\nAgent: answer\nUser: second") == "second"


@pytest.mark.parametrize("transcript", ["", "no speakers here", [], {}, 5, None, [1, {"role": "user", "content": None}]])
def test_unreadable_transcript_asks_to_repeat(model, transcript):
    body = ask(transcript).json()
    assert body == {"reply": TEXT["not_heard"]["te"], "outcome": "not_heard"} and not model.seen


def test_emergency_is_answered_by_code(model):
    body = ask("Agent: నమస్తే\nUser: మా నాన్న పురుగుల మందు తాగాడు").json()
    assert body["reply"] == TEXT["poisoning"]["te"] and not model.seen


def test_a_dose_is_never_returned(model):
    model.replies += [say("Mix 2 ml per litre"), say("Use 5 ml")]
    assert ask("User: how much medicine?", language="English").json()["reply"] == TEXT["chemical"]["en"]


def test_calls_remember_and_stay_apart(model):
    model.replies += [say("మంచిది"), say("మీ పంట వరి"), say("చెప్పండి")]
    ask("User: నా పంట వరి")
    ask("User: నా పంట వరి\nAgent: మంచిది\nUser: నా పంట ఏది?")
    ask("User: నమస్కారం", call_id="c2")
    assert "నా పంట వరి" in str(model.seen[1]) and "నా పంట వరి" not in str(model.seen[2])


def test_follows_a_change_of_language(model):
    model.replies.append(say("ठीक है, बताइए।"))
    assert ask("User: अब हिंदी में बात करो", language="Telugu").json()["outcome"] == "answered"
    assert "Reply only in Hindi" in model.seen[0][0]["content"]


def test_failure_and_slowness_still_give_a_sentence(model, monkeypatch):
    model.replies.append(SarvamUnavailable("down"))
    assert "112" in ask("User: నమస్కారం").json()["reply"]
    monkeypatch.setattr(phone, "ANSWER_SECONDS", 0.05)

    async def slow(messages, tools=None, must_use=""):
        await asyncio.sleep(1)
    monkeypatch.setattr(sarvam_service, "chat", slow)
    assert ask("User: నమస్కారం", call_id="c3").json()["outcome"] == "unavailable"


def test_turn_limit_gives_a_sentence_not_an_error(model, monkeypatch):
    monkeypatch.setattr(agent_module, "MAX_TURNS_PER_CALL", 0)
    result = ask("User: నమస్కారం")
    assert result.status_code == 200 and result.json()["outcome"] == "unavailable"
