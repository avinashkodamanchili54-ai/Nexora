"""Web call link tests. Sarvam and the voice are replaced."""

import pytest
from starlette.websockets import WebSocketDisconnect

from app.routers import web_call
from app.services.phone_voice import greeting
from app.services.call_agent_service import TEXT
from tests.test_call_agent import say
from tests.test_vobiz_phone import phone, start, talk  # noqa: F401


@pytest.fixture
def web(phone, monkeypatch):  # noqa: F811
    monkeypatch.setenv("PHONE_TOOL_SECRET", "s" * 40)
    web_call.used.clear()
    web_call.live.clear()
    return phone


def turn(ws):
    events = []
    while not events or events[-1]["event"] != "checkpoint":
        events.append(ws.receive_json())
    ws.send_json({"event": "playedStream", "name": events[-1]["name"]})
    return [e["event"] for e in events], next(e["text"] for e in events if e["event"] == "caption")


def test_page_and_whole_call(web):
    link = web_call.make_link(5)
    page = web.get(f"/call/{link}")
    assert page.status_code == 200 and "NONCE" not in page.text and "no-store" in page.headers["Cache-Control"]
    web.heard.append("నా పంట వరి")
    web.replies.append(say("మీ పంట వయసు ఎంత?"))
    with web.websocket_connect(f"/call/{link}/stream") as ws:
        start(ws)
        assert turn(ws)[1] == greeting("te")
        ws.send_json({"event": "media", "media": {"payload": "A" * 30_000}})  # too big, ignored
        talk(ws)
        events, caption = turn(ws)
        assert events[0] == "thinking" and caption == "మీ పంట వయసు ఎంత?"
        assert next(iter(web_call.live)).id.startswith("web-")  # not the visitor's "c1"
        with web.websocket_connect(f"/call/{link}/stream") as second:
            assert second.receive_json()["event"] == "busy"
    assert not web_call.live


def test_bad_links_are_refused(web, monkeypatch):
    good = web_call.make_link(5)
    expires, signature = good.split("-")
    bad = [web_call.make_link(-1), f"{int(expires) + 999}-{signature}", f"{expires}-", "x", "é-é"]
    monkeypatch.setenv("PHONE_TOOL_SECRET", "short")
    bad.append(good)
    for i, link in enumerate(bad):
        monkeypatch.setenv("PHONE_TOOL_SECRET", "short" if i == len(bad) - 1 else "s" * 40)
        assert web.get(f"/call/{link}").status_code == 404
        with pytest.raises(WebSocketDisconnect), web.websocket_connect(f"/call/{link}/stream"):
            pass
    with pytest.raises(ValueError):
        web_call.make_link(5)


def test_limits(web, monkeypatch):
    monkeypatch.setattr(web_call, "CALLS_PER_LINK", 1)
    monkeypatch.setattr(web_call, "CALL_SECONDS", 0.3)
    link = web_call.make_link(5)
    with web.websocket_connect(f"/call/{link}/stream") as ws:
        assert ws.receive_json()["event"] == "stop"  # too long
    with web.websocket_connect(f"/call/{link}/stream") as ws:
        assert ws.receive_json()["event"] == "used_up"
