"""Exotel Voicebot tests, using the messages in Exotel's guide. Sarvam and the voice are replaced."""

import base64

import pytest
from starlette.websockets import WebSocketDisconnect

from app.routers import exotel_live
from app.services.phone_voice import greeting
from app.services.call_agent_service import TEXT
from tests.test_call_agent import say
from tests.test_vobiz_phone import hiss, phone, tone  # noqa: F401


@pytest.fixture
def path(monkeypatch):
    monkeypatch.setenv("PHONE_TOOL_SECRET", "s" * 40)
    exotel_live.live.clear()
    return f"/exotel/{exotel_live.path_secret()}/stream"


def spoke(ws):
    events = []
    while not events or events[-1]["event"] != "mark":
        events.append(ws.receive_json())
    assert all(e["stream_sid"] == "MZ1" for e in events)
    sound = [base64.b64decode(e["media"]["payload"]) for e in events if e["event"] == "media"]
    assert sound and all(len(s) <= 3200 for s in sound)
    ws.send_json({"event": "mark", "stream_sid": "MZ1", "mark": events[-1]["mark"]})
    return events[0]["event"]


def test_a_whole_call(phone, path):  # noqa: F811
    phone.heard.append("నా పంట వరి")
    phone.replies.append(say("మీ పంట వయసు ఎంత?"))
    with phone.websocket_connect(path) as ws:
        ws.send_json({"event": "connected"})
        ws.send_json({"event": "start", "sequence_number": "1", "stream_sid": "MZ1",
                      "start": {"stream_sid": "MZ1", "call_sid": "CA1", "media_format": {"sample_rate": "8000"}}})
        spoke(ws)
        sound = tone(600) + hiss(1200)
        for i in range(0, len(sound), 320):
            ws.send_json({"event": "media", "stream_sid": "MZ1", "media": {"payload": base64.b64encode(sound[i:i + 320]).decode()}})
        spoke(ws)
        ws.send_json({"event": "dtmf", "stream_sid": "MZ1", "dtmf": {"digit": "0", "duration": "120"}})
        assert spoke(ws) == "clear"
        ws.send_json({"event": "stop", "stream_sid": "MZ1", "stop": {"call_sid": "CA1", "reason": "canceled or call ended"}})
        assert ws.receive()["type"] == "websocket.close"
    assert [t for _, t in phone.spoken] == [greeting("te"), "మీ పంట వయసు ఎంత?", TEXT["help"]["te"]]
    assert not exotel_live.live


def test_refused(phone, path, monkeypatch):  # noqa: F811
    def refused(p):
        with pytest.raises(WebSocketDisconnect), phone.websocket_connect(p):
            pass
    refused("/exotel/wrong/stream")
    monkeypatch.setattr(exotel_live, "MAX_CALLS", 0)
    refused(path)
    monkeypatch.setenv("PHONE_TOOL_SECRET", "")
    refused(path)


def test_long_call_is_ended(phone, path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(exotel_live, "CALL_SECONDS", 0.2)
    with phone.websocket_connect(path) as ws:
        assert ws.receive()["type"] == "websocket.close"
