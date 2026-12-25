"""Phone calls through Exotel's Voicebot step, using live audio.

This only translates Exotel's messages. The call itself is the shared code in vobiz_phone.
"""

import asyncio
import hmac
import json
import logging
import os
import re

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.routers.exotel_phone import path_secret
from app.data import alert_call_store
from app.data.store import DatabaseUnavailable
from app.routers.vobiz_phone import Call, run
from app.services import alert_calls
from app.services.call_agent_service import TEXT, call_agent_service

router = APIRouter(prefix="/exotel", tags=["Exotel"])

log = logging.getLogger("call_agent")
CALL_SECONDS = 600
LOOK_SECONDS = 3  # to find out whether we made this call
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
    alert: dict = {}   # set when we rang the farmer about an alert
    asked = False

    async def open(self) -> None:
        if alert_calls.switched_on():
            try:
                self.alert = await asyncio.wait_for(asyncio.to_thread(alert_call_store.answered, self.id), LOOK_SECONDS) or {}
            except (DatabaseUnavailable, asyncio.TimeoutError) as exc:
                log.warning("alert call not looked up error=%s", type(exc).__name__)
        if self.alert:
            self.language, self.caller = self.alert["language"], self.alert["phone"]
            call_agent_service.begin_with(self.id, self.language, self.caller, self.alert["words"])
            await self.say(self.alert["words"], answer=True)
            return
        ours = re.sub(r"\D", "", os.getenv("EXOTEL_NUMBER", ""))[-10:]
        if ours and re.sub(r"\D", "", self.caller)[-10:] == ours:
            self.caller = ""  # our own number is not a farmer: nothing may be saved under it
        await super().open()

    async def reply_to(self, sound: bytes) -> None:
        self.asked = True
        await super().reply_to(sound)

    def key(self, digit: str) -> None:
        if digit == "9" and self.alert and not self.asked:   # later, a 9 can be part of an answer
            self.do(self._no_more_calls())
            return
        super().key(digit)

    async def _no_more_calls(self) -> None:
        await self.send("clearAudio")
        try:
            await asyncio.to_thread(alert_call_store.set_agreed, self.alert["user_id"], False)
        except DatabaseUnavailable:
            await self.say(TEXT["unavailable"][self.language])
            return
        await self.say(alert_calls.TEXT[self.language]["stopped"])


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
