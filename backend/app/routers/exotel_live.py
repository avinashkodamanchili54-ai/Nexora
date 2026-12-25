"""Incoming phone calls through Exotel's Voicebot step, using live audio.

This only translates Exotel's messages. The call itself is the shared code in vobiz_phone.
"""

import asyncio
import hmac
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.routers.exotel_phone import path_secret
from app.routers.vobiz_phone import Call, run

router = APIRouter(prefix="/exotel", tags=["Exotel"])

CALL_SECONDS = 300
MAX_CALLS = 3  # protects the Sarvam credit and this small server
live: set = set()


class ExotelSocket:
    """Looks like the socket the call code expects, but speaks Exotel's language."""

    def __init__(self, socket: WebSocket) -> None:
        self.socket = socket

    async def receive_text(self) -> str:
        message = json.loads(await self.socket.receive_text())
        event = message.get("event")
        if event == "stop":
            raise WebSocketDisconnect(1000)
        if event == "start":
            start = message["start"]
            message = {"event": "start", "start": {"callId": start["call_sid"], "streamId": start["stream_sid"],
                                                    "from": start.get("from")}}  # Exotel leaves this out for some accounts
        elif event == "mark":
            message = {"event": "playedStream", "name": message["mark"]["name"]}
        return json.dumps(message)

    async def send_text(self, text: str) -> None:
        message = json.loads(text)
        out = {"event": message["event"], "stream_sid": message["streamId"]}
        if message["event"] == "playAudio":
            out.update(event="media", media={"payload": message["media"]["payload"]})
        elif message["event"] == "checkpoint":
            out.update(event="mark", mark={"name": message["name"]})
        elif message["event"] == "clearAudio":
            out["event"] = "clear"
        await self.socket.send_text(json.dumps(out))

    async def close(self) -> None:
        await self.socket.close()


class ExotelCall(Call):
    chunk = 3200  # 200 ms; Exotel's two guides ask for at least 1,600 or 3,200 bytes


@router.websocket("/{secret}/stream")
async def stream(socket: WebSocket, secret: str):
    good = path_secret()
    if not good or not hmac.compare_digest(good.encode(), secret.encode()) or len(live) >= MAX_CALLS:
        await socket.close(code=1008)
        return
    await socket.accept()
    call = ExotelCall(ExotelSocket(socket))
    live.add(call)
    try:
        async with asyncio.timeout(CALL_SECONDS):
            await run(call)
        await socket.close()
    except (TimeoutError, RuntimeError):
        try:
            await socket.close()
        except RuntimeError:
            pass  # already gone
    finally:
        live.discard(call)
