"""Exotel route tests. Exotel, Sarvam and the voice are replaced."""

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app.phone_main import app
from app.routers import exotel_phone as ex
from app.services.call_agent_service import TEXT, CallAgentService
from app.services.sarvam_service import SarvamUnavailable, sarvam_service
from tests.test_call_agent import say

REC = "https://recordings.exotel.com/x/c1.mp3"


@pytest.fixture
def phone(monkeypatch):
    heard, replies, spoken = [], [], []

    async def chat(messages, tools=None, must_use=""):
        return replies.pop(0)

    async def transcribe(audio, content_type, language):
        said = heard.pop(0)
        if isinstance(said, Exception):
            raise said
        return said

    async def speech(text, language):
        spoken.append((language, text))
        return b"voice"

    async def convert(sound):
        return b"\1\0" * 100

    async def download(url):
        return b"sound"

    monkeypatch.setenv("PHONE_TOOL_SECRET", "s" * 40)
    monkeypatch.setenv("PHONE_PUBLIC_URL", "https://example.test")
    monkeypatch.setattr(sarvam_service, "chat", chat)
    monkeypatch.setattr(sarvam_service, "transcribe", transcribe)
    for name, value in {"speech": speech, "phone_mp3": convert, "phone_pcm": convert, "_download": download,
                        "prepare_soon": lambda language: None, "call_agent_service": CallAgentService()}.items():
        monkeypatch.setattr(ex, name, value)
    ex.calls.clear()
    ex.sounds.clear()
    with TestClient(app, follow_redirects=False) as client:
        def ask(path, sid="c1", **query):
            return client.get(f"/exotel/{ex.path_secret()}/{path}", params={"CallSid": sid, **query})
        ask.client, ask.heard, ask.replies, ask.spoken = client, heard, replies, spoken
        yield ask


def turn(phone):
    assert phone("heard", RecordingUrl=REC).status_code == 200
    return phone("ready").status_code


def test_a_whole_call(phone):
    first = phone("say").json()
    url = first["gather_prompt"]["audio_url"]
    assert url.startswith("https://example.test/exotel/") and first["max_input_digits"] == 1
    assert phone.client.get(url.removeprefix("https://example.test")).headers["content-type"] == "audio/mpeg"
    assert phone("key").status_code == 200
    phone.heard += ["నా పంట వరి", "మా నాన్న పురుగుల మందు తాగాడు", SarvamUnavailable("down")]
    phone.replies.append(say("మీ పంట వయసు ఎంత?"))
    assert [turn(phone), turn(phone), turn(phone)] == [200] * 3
    assert phone("say").json()["gather_prompt"]["audio_url"] != url
    assert [t for _, t in phone.spoken] == [
        TEXT["greeting"]["te"], "మీ పంట వయసు ఎంత?", TEXT["poisoning"]["te"], TEXT["unavailable"]["te"]]
    assert phone("wait").text.endswith(".mp3") and phone("wait", sid="").status_code == 200


def test_keys(phone):
    phone("say")
    assert [phone("key", digits=d).status_code for d in ('"1"', '"0"', '"*"', '""')] == [302, 302, 302, 200]
    assert phone.spoken[1:] == [("hi", TEXT["greeting"]["hi"]), ("hi", TEXT["help"]["hi"])]


def test_silence_and_long_calls_end(phone):
    phone.heard += ["", ""]
    assert [turn(phone), turn(phone)] == [200, 302]
    ex.calls["c1"].turns = ex.MAX_TURNS
    assert phone("heard").status_code == 302


def test_slow_answer(phone, monkeypatch):
    async def slow(*_):
        await asyncio.sleep(0.3)
        return "నమస్తే"
    monkeypatch.setattr(ex, "WAIT_SECONDS", 0.05)
    monkeypatch.setattr(ex.call_agent_service, "phone_reply", slow)
    phone.heard.append("వరి")
    phone("say")
    assert turn(phone) == 200
    phone("heard", RecordingUrl=REC)  # asked twice: must not start twice
    assert "text" in phone("say").json()["gather_prompt"]
    __import__("time").sleep(0.4)
    assert "audio_url" in phone("say").json()["gather_prompt"]


def test_strangers_are_refused(phone, monkeypatch):
    assert phone.client.get("/exotel/wrong/say?CallSid=c1").status_code == 404
    assert phone("say", sid="../x").status_code == 422
    assert phone("audio/nothing.mp3").status_code == 404
    monkeypatch.setenv("PHONE_TOOL_SECRET", "short")
    assert phone.client.get("/exotel/x/say?CallSid=c1").status_code == 503


def test_download_only_from_exotel_and_retries(monkeypatch):
    asked = []

    def reply(request):
        asked.append(request)
        return httpx.Response(200, content=b"sound") if len(asked) > 1 else httpx.Response(404)

    real, nap = httpx.AsyncClient, asyncio.sleep
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(reply), **kw))
    monkeypatch.setattr(ex.asyncio, "sleep", lambda s: nap(0))
    for bad in ("http://recordings.exotel.com/a", "https://exotel.com.evil.test/a", "https://127.0.0.1/a", "https://evilexotel.com/a"):
        assert asyncio.run(ex._download(bad)) == b""
    assert not asked
    assert asyncio.run(ex._download(REC)) == b"sound" and len(asked) == 2
