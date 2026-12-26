"""Vobiz live-audio tests. Vobiz, Sarvam and the voice are replaced; no call is placed."""

import base64
import hashlib
import hmac
import re
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.phone_main import app
from app.routers import vobiz_phone
from app.services.phone_voice import greeting
from app.services.call_agent_service import TEXT, CallAgentService
from app.services.phone_ear import END_YES_NO_MS, Ear
from app.services.sarvam_service import SarvamUnavailable, sarvam_service
from scripts import vobiz_call
from tests.test_call_agent import say

URL, TOKEN = "https://example.test", "test-token"


def tone(ms, level=3000):
    return (np.sin(np.arange(8 * ms) * 0.3) * level).astype("<i2").tobytes()


def hiss(ms, level=60):
    return np.random.default_rng(1).normal(0, level, 8 * ms).astype("<i2").tobytes()


@pytest.fixture
def phone(monkeypatch):
    spoken, heard, replies = [], [], []

    async def chat(messages, tools=None, must_use=""):
        return replies.pop(0)

    async def transcribe(audio, content_type, language):
        said = heard.pop(0)
        if isinstance(said, Exception):
            raise said
        return said

    async def speech(text, language):
        spoken.append((language, text))
        return b"mp3"

    async def pcm(_):
        return b"\1\0" * 640

    monkeypatch.setenv("VOBIZ_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("PHONE_PUBLIC_URL", URL + "/")
    monkeypatch.setattr(sarvam_service, "chat", chat)
    monkeypatch.setattr(sarvam_service, "transcribe", transcribe)
    monkeypatch.setattr(vobiz_phone, "speech", speech)
    monkeypatch.setattr(vobiz_phone, "phone_pcm", pcm)
    monkeypatch.setattr(vobiz_phone, "prepare_soon", lambda language: None)
    monkeypatch.setattr(vobiz_phone, "call_agent_service", CallAgentService())
    vobiz_phone.tickets.clear()
    with TestClient(app) as client:
        client.spoken, client.heard, client.replies = spoken, heard, replies
        yield client


def answer(client, token=TOKEN, **form):
    nonce = "12345678901234567890"
    signed = hmac.new(token.encode(), f"{URL}/vobiz/answer.{nonce}".encode(), hashlib.sha256).digest()
    headers = {"X-Vobiz-Signature-V3": base64.b64encode(signed).decode(), "X-Vobiz-Signature-V3-Nonce": nonce}
    return client.post("/vobiz/answer", data=form or {"CallUUID": "c1"}, headers=headers)


def path(client):
    return re.search(r"wss://example\.test(/vobiz/stream\?ticket=[\w-]+)<", answer(client).text).group(1)


def start(ws):
    ws.send_json({"event": "start", "start": {"callId": "c1", "streamId": "s1"}})


def spoke(ws):
    """Reads one spoken sentence and tells the server it finished playing."""
    events = []
    while not events or events[-1]["event"] != "checkpoint":
        events.append(ws.receive_json())
    assert all(e["streamId"] == "s1" for e in events)
    assert any(e["event"] == "playAudio" and e["media"]["sampleRate"] == 8000 for e in events)
    ws.send_json({"event": "playedStream", "name": events[-1]["name"]})
    return [e["event"] for e in events]


def talk(ws, sound=None):
    sound = sound or tone(600) + hiss(5100)
    for i in range(0, len(sound), 320):
        ws.send_json({"event": "media", "media": {"payload": base64.b64encode(sound[i:i + 320]).decode()}})


def test_a_whole_call(phone):
    phone.heard += ["నా పంట వరి", ""]
    phone.replies.append(say("మీ పంట వయసు ఎంత?"))
    with phone.websocket_connect(path(phone)) as ws:
        start(ws)
        spoke(ws)
        talk(ws)
        spoke(ws)
        talk(ws)
        spoke(ws)
    assert phone.spoken == [("te", greeting("te")), ("te", "మీ పంట వయసు ఎంత?"), ("te", TEXT["not_heard"]["te"])]


def test_poisoning_and_broken_hearing(phone):
    phone.heard += ["మా నాన్న పురుగుల మందు తాగాడు", SarvamUnavailable("down")]
    with phone.websocket_connect(path(phone)) as ws:
        start(ws)
        spoke(ws)
        talk(ws)
        spoke(ws)
        talk(ws)
        spoke(ws)
    assert [t for _, t in phone.spoken[1:]] == [TEXT["poisoning"]["te"], TEXT["unavailable"]["te"]]


def test_keys_interrupt_and_change_language(phone):
    with phone.websocket_connect(path(phone)) as ws:
        start(ws)
        spoke(ws)
        ws.send_json({"event": "dtmf", "dtmf": {"digit": "#"}})
        assert spoke(ws)[0] == "clearAudio"
        ws.send_json({"event": "dtmf", "dtmf": {"digit": "0"}})
        spoke(ws)
        ws.send_json({"event": "dtmf", "dtmf": {"digit": "*"}})
        spoke(ws)
    assert phone.spoken[1:] == [("hi", greeting("hi")), ("hi", TEXT["help"]["hi"]), ("hi", TEXT["help"]["hi"])]


def test_it_does_not_listen_to_itself(phone):
    phone.heard.append("should not be used")
    with phone.websocket_connect(path(phone)) as ws:
        start(ws)
        talk(ws)  # sound while the greeting is still playing
        spoke(ws)
        ws.send_text("not json")
        ws.send_json({"event": "media", "media": {"payload": "%%%"}})
        ws.send_json({"event": "dtmf", "dtmf": {"digit": "*"}})
        spoke(ws)
    assert len(phone.heard) == 1


def test_silence_ends_the_call(phone, monkeypatch):
    monkeypatch.setattr(vobiz_phone, "SILENCE_SECONDS", 0.05)
    with phone.websocket_connect(path(phone)) as ws:
        start(ws)
        for _ in range(vobiz_phone.MAX_SILENCES):
            spoke(ws)
        assert ws.receive_json()["event"] == "stop"
    assert phone.spoken[-1][1] == TEXT["not_heard"]["te"]


def test_no_voice_ends_the_call(phone, monkeypatch):
    async def silent(_):
        return b""
    monkeypatch.setattr(vobiz_phone, "phone_pcm", silent)
    with phone.websocket_connect(path(phone)) as ws:
        start(ws)
        assert ws.receive_json()["event"] == "stop"


def test_only_vobiz_gets_in_and_each_ticket_works_once(phone, monkeypatch):
    assert answer(phone, token="wrong").status_code == 403
    assert phone.post("/vobiz/answer", data={"CallUUID": "c1"}).status_code == 403
    assert answer(phone, From="1").status_code == 422
    used = path(phone)
    with phone.websocket_connect(used):
        pass
    old = path(phone)
    vobiz_phone.tickets[old.split("=")[1]] = time.monotonic() - 61
    for bad in (used, old, "/vobiz/stream", "/vobiz/stream?ticket=guess"):
        with pytest.raises(WebSocketDisconnect), phone.websocket_connect(bad):
            pass
    monkeypatch.delenv("VOBIZ_AUTH_TOKEN")
    assert answer(phone).status_code == 503


def test_ear():
    ear = Ear()
    assert ear.feed(hiss(3000)) is None and not ear.hearing
    said = ear.feed(tone(800) + hiss(300) + tone(400) + hiss(5100))
    assert said and 1500 < len(said) / 16 < 2300  # one utterance, short pause kept
    assert ear.feed(tone(60) + hiss(5100)) is None  # a click is not speech
    noisy = Ear()  # a steady fan must not count as talking for ever
    noisy.feed(hiss(6000, 200))
    assert noisy.feed(tone(800, 6000) + hiss(5100, 200))
    assert Ear().feed(tone(26_000))  # someone who never stops is still answered


@pytest.mark.parametrize("trial, calls", [(True, 1), (False, 0), (None, 0)])
def test_call_script_only_uses_a_trial(monkeypatch, trial, calls):
    for name in vobiz_call.NAMES:
        monkeypatch.setenv(name, "https://example.test" if "URL" in name else "x1")
    sent = []

    def reply(request):
        if request.method == "POST":
            sent.append(request)
            return httpx.Response(201, json={"request_uuid": "r1"})
        return httpx.Response(200, json={"is_trial_account": trial} if trial is not None else {})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(reply), **kw))
    monkeypatch.setattr(httpx, "get", lambda url, timeout: httpx.Response(200, request=httpx.Request("GET", url)))
    if calls:
        assert vobiz_call.main(["+919876543210"]) == "r1"
    else:
        with pytest.raises(SystemExit):
            vobiz_call.main(["+919876543210"])
    assert len(sent) == calls
    with pytest.raises(SystemExit):
        vobiz_call.main(["+14155550100"])


def test_a_pause_to_think_does_not_end_the_question():
    ear = Ear()
    assert ear.feed(tone(800) + hiss(2500) + tone(800) + hiss(2900)) is None
    said = ear.feed(hiss(200))
    assert 4.2 < len(said) / 16000 < 4.9, "the silence after the question is not sent, because it is charged for"


def test_a_click_on_the_line_does_not_start_the_wait_again():
    assert Ear().feed(tone(800) + hiss(2000) + tone(40) + hiss(1100)) is not None


def test_a_yes_is_heard_sooner():
    ear = Ear()
    ear.end_ms = END_YES_NO_MS
    assert ear.feed(tone(500) + hiss(2100)) is not None


def test_ticks_while_thinking_and_stops_when_the_answer_comes(phone, monkeypatch):
    import asyncio

    async def slow(*args, **kwargs):
        await asyncio.sleep(0.3)
        return "ok"
    monkeypatch.setattr(vobiz_phone, "TICK_SECONDS", 0.05)
    monkeypatch.setattr(vobiz_phone.call_agent_service, "phone_reply", slow)
    tick = base64.b64encode(vobiz_phone.TICK[:640]).decode()
    phone.heard.append("hello")
    with phone.websocket_connect(path(phone)) as ws:
        start(ws)
        spoke(ws)
        talk(ws)
        events = []
        while not events or events[-1]["event"] != "checkpoint":
            events.append(ws.receive_json())
        sounds = [e["media"]["payload"] for e in events if e["event"] == "playAudio"]
        last = max(i for i, x in enumerate(sounds) if x == tick)
        answer_at = sounds.index(base64.b64encode((b"\1\0" * 640)[:640]).decode())
        assert sounds.count(tick) >= 3 and last < answer_at
