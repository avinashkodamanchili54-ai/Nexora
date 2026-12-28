"""Twilio route tests. Twilio, Sarvam and the voice are replaced; no call is placed."""

import asyncio
import re

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from app.phone_main import app
from app.routers import twilio_phone
from app.services.call_agent_service import TEXT, CallAgentService
from app.services.sarvam_service import sarvam_service
from app.services.voice_service import voice_service
from tests.test_call_agent import say

URL, TOKEN = "https://example.test", "test-token"


@pytest.fixture
def phone(monkeypatch):
    spoken, replies = [], []

    async def chat(messages, tools=None, must_use=""):
        reply = replies.pop(0)
        if isinstance(reply, float):
            await asyncio.sleep(reply)
            return say("మంచిది")
        return reply

    async def synthesize(text, language="en", rate="+0%"):
        spoken.append((language, text))
        return b"mp3"

    monkeypatch.setenv("TWILIO_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("PHONE_PUBLIC_URL", URL + "/")
    monkeypatch.setattr(sarvam_service, "chat", chat)
    monkeypatch.setattr(voice_service, "synthesize", synthesize)
    monkeypatch.setattr(twilio_phone, "call_agent_service", CallAgentService())
    twilio_phone.calls.clear()
    twilio_phone.fixed_audio.clear()
    real_prepare = twilio_phone._prepare_soon
    monkeypatch.setattr(twilio_phone, "_prepare_soon", lambda language: None)
    with TestClient(app) as client:  # one event loop for the whole call, like the real server
        def post(path, sid="CA1", signature=None, **form):
            form = {"CallSid": sid, **form}
            signed = RequestValidator(TOKEN).compute_signature(f"{URL}/twilio/{path}", form)
            return client.post(f"/twilio/{path}", data=form, headers={"X-Twilio-Signature": signature or signed})
        post.client, post.spoken, post.replies, post.real_prepare = client, spoken, replies, real_prepare
        yield post


def test_a_whole_call(phone):
    phone.replies.append(say("మీ పంట వయసు ఎంత?"))
    first = phone("start")
    assert first.status_code == 200 and 'language="te-IN"' in first.text and "speech dtmf" in first.text
    assert phone("answer", SpeechResult="నా పంట వరి").status_code == 200
    assert phone.spoken == [("te", TEXT["greeting"]["te"]), ("te", "మీ పంట వయసు ఎంత?")]


def test_audio_can_be_fetched_but_not_guessed(phone):
    path = re.search(r"https://example.test(/twilio/audio/[^<]+)", phone("start").text)[1]
    assert phone.client.get(path).content == b"mp3"
    assert phone.client.get("/twilio/audio/CA1/guess.mp3").status_code == 404
    assert phone.client.get("/twilio/audio/CA9/guess.mp3").status_code == 404


@pytest.mark.parametrize("path", ["start", "answer", "wait"])
def test_unsigned_requests_are_refused(phone, path):
    assert phone(path, signature="fake").status_code == 403 and not phone.spoken


def test_refuses_to_run_when_not_set_up(phone, monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "")
    assert phone("start").status_code == 503


def test_emergency_and_dose(phone):
    phone("answer", SpeechResult="మా నాన్న పురుగుల మందు తాగాడు")
    phone.replies += [say("2 ml కలపండి"), say("5 ml కలపండి")]
    phone("answer", SpeechResult="ఏ మందు వేయాలి")
    assert [t for _, t in phone.spoken] == [TEXT["poisoning"]["te"], TEXT["chemical"]["te"]]


def test_keys(phone):
    phone("start")
    phone("answer", Digits="0")
    phone("answer", Digits="*")
    assert 'language="hi-IN"' in phone("answer", Digits="#").text
    assert [t for _, t in phone.spoken] == [TEXT["greeting"]["te"], TEXT["help"]["te"], TEXT["greeting"]["hi"]]  # the repeat used the kept audio


def test_silence_asks_once_then_hangs_up(phone):
    assert "<Gather" in phone("answer").text
    assert "<Hangup" in phone("answer").text and len(phone.spoken) == 1


def test_a_slow_answer_is_collected_later(phone, monkeypatch):
    monkeypatch.setattr(twilio_phone, "REPLY_SECONDS", 0.05)
    phone.replies.append(0.3)
    first = phone("answer", SpeechResult="నమస్కారం")
    assert "<Redirect" in first.text and "/twilio/wait" in first.text and not phone.spoken
    import time
    time.sleep(0.4)
    assert "<Play" in phone("wait").text and phone.spoken == [("te", "మంచిది")]


def test_a_slow_voice_never_holds_up_twilio(phone, monkeypatch):
    import time

    async def slow(text, language="en", rate="+0%"):
        await asyncio.sleep(0.3)
        return b"mp3"
    monkeypatch.setattr(voice_service, "synthesize", slow)
    monkeypatch.setattr(twilio_phone, "REPLY_SECONDS", 0.05)
    assert "<Redirect" in phone("answer", SpeechResult="మా నాన్న పురుగుల మందు తాగాడు").text
    time.sleep(0.4)
    assert "<Play" in phone("wait").text


def test_emergency_voice_is_ready_before_it_is_needed(phone, monkeypatch):
    monkeypatch.setattr(twilio_phone, "_prepare_soon", phone.real_prepare)
    phone("start")
    phone("start", sid="CA2")
    assert ("te", TEXT["poisoning"]["te"]) in twilio_phone.fixed_audio
    before = len(phone.spoken)
    assert "<Play" in phone("answer", SpeechResult="మా నాన్న పురుగుల మందు తాగాడు").text and len(phone.spoken) == before


def test_voice_failure_still_says_something(phone, monkeypatch):
    async def broken(text, language="en", rate="+0%"):
        raise RuntimeError
    monkeypatch.setattr(voice_service, "synthesize", broken)
    assert "112" in phone("start").text


def test_calls_stay_apart(phone):
    phone("answer", sid="CA1", Digits="#")
    assert 'language="te-IN"' in phone("start", sid="CA2").text
