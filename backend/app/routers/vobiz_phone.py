"""Phone calls through Vobiz, an Indian phone company, using live audio.

Vobiz only carries the sound. Sarvam understands the speech, and our agent decides every answer.
The farmer's sound is kept in memory for one sentence and never saved.
"""

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from typing import Dict, Optional
from xml.sax.saxutils import escape

from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect

from app.services import case_flow
from app.services.call_agent_service import TEXT, call_agent_service
from app.services.phone_ear import Ear, as_wav
from app.services.phone_voice import greeting, phone_pcm, prepare_soon, speech
from app.services.sarvam_service import SarvamUnavailable, sarvam_service

log = logging.getLogger("call_agent")
router = APIRouter(prefix="/vobiz", tags=["Vobiz"])

TICKET_SECONDS = 60
SILENCE_SECONDS = 8
MAX_SILENCES = 2
NEXT_LANGUAGE = {"te": "hi", "hi": "en", "en": "te"}
tickets: Dict[str, float] = {}


def public_url() -> str:
    return os.getenv("PHONE_PUBLIC_URL", "").strip().rstrip("/")


def _sign(token: str, message: str, kind) -> str:
    return base64.b64encode(hmac.new(token.encode(), message.encode(), kind).digest()).decode()


@router.post("/answer")
async def answer(request: Request):
    """Vobiz asks what to do when the phone is picked up. Refuses anything Vobiz did not sign."""
    token = os.getenv("VOBIZ_AUTH_TOKEN", "").strip()
    if not token or not public_url().startswith("https://"):
        raise HTTPException(status_code=503, detail="Vobiz is not set up.")
    form = {k: str(v) for k, v in (await request.form()).items()}
    url = f"{public_url()}/vobiz/answer"
    nonce = request.headers.get("X-Vobiz-Signature-V3-Nonce", "")
    expected = _sign(token, f"{url}.{nonce}", hashlib.sha256)
    if not nonce or not hmac.compare_digest(expected.encode(), request.headers.get("X-Vobiz-Signature-V3", "").encode()):
        raise HTTPException(status_code=403, detail="Not signed by Vobiz.")
    if not form.get("CallUUID"):
        raise HTTPException(status_code=422, detail="No call id.")
    now = time.monotonic()
    for old in [t for t, made in tickets.items() if now - made > TICKET_SECONDS]:
        tickets.pop(old)
    ticket = secrets.token_urlsafe(32)
    tickets[ticket] = now
    stream = f"wss://{public_url().removeprefix('https://')}/vobiz/stream?ticket={ticket}"
    return Response(
        '<?xml version="1.0" encoding="UTF-8"?>\n<Response><Stream bidirectional="true" keepCallAlive="true" '
        f'contentType="audio/x-l16;rate=8000">{escape(stream)}</Stream></Response>',
        media_type="application/xml",
    )


class Call:
    """One live call. While the agent thinks or talks, the farmer's sound is ignored, so it never hears itself."""

    chunk = 640  # 40 ms

    def __init__(self, socket: WebSocket) -> None:
        self.socket = socket
        self.id = self.stream = ""
        self.caller = ""
        self.language = "te"
        self.last = ""
        self.ear = Ear()
        self.listening = False
        self.silences = 0
        self.turn = 0
        self.task: Optional[asyncio.Task] = None
        self.timer: Optional[asyncio.Task] = None

    async def send(self, event: str, **more) -> None:
        await self.socket.send_text(json.dumps({"event": event, "streamId": self.stream, **more}))

    def do(self, work) -> None:
        """Start new work and drop whatever was being said or thought."""
        self._stop_tasks()
        self.listening = False
        self.turn += 1
        self.task = asyncio.create_task(self._safely(work))

    async def _safely(self, work) -> None:
        try:
            await work
        except (WebSocketDisconnect, RuntimeError):
            pass  # the farmer hung up
        except Exception as exc:
            log.error("phone call failed error=%s", type(exc).__name__)
            await self.socket.close()

    def _stop_tasks(self) -> None:
        for task in (self.task, self.timer):
            if task and task is not asyncio.current_task():
                task.cancel()

    async def say(self, text: str) -> None:
        self.last = text
        mp3 = await speech(text, self.language)
        pcm = await phone_pcm(mp3) if mp3 else b""
        if not pcm:
            log.error("no voice for a reply")
            await self.send("stop")
            return
        for i in range(0, len(pcm), self.chunk):
            media = {"contentType": "audio/x-l16", "sampleRate": 8000, "payload": base64.b64encode(pcm[i:i + self.chunk]).decode()}
            await self.send("playAudio", media=media)
        await self.send("checkpoint", name=str(self.turn))
        # Vobiz says when it finished playing. If that message is lost, carry on anyway.
        self.timer = asyncio.create_task(self._played_anyway(self.turn, len(pcm) / 16000 + 3))

    async def _played_anyway(self, turn: int, seconds: float) -> None:
        await asyncio.sleep(seconds)
        self.played(str(turn))

    def played(self, name: str) -> None:
        if name != str(self.turn) or self.listening:
            return
        self.ear.reset()
        self.listening = True
        old, self.timer = self.timer, asyncio.create_task(self._wait_for_speech())
        if old and old is not asyncio.current_task():
            old.cancel()

    async def _wait_for_speech(self) -> None:
        await asyncio.sleep(SILENCE_SECONDS)
        if self.ear.hearing:
            return
        self.silences += 1
        self.timer = None
        self.do(self.send("stop") if self.silences >= MAX_SILENCES else self.say(TEXT["not_heard"][self.language]))

    async def reply_to(self, sound: bytes) -> None:
        try:
            heard = await sarvam_service.transcribe(as_wav(sound), "audio/wav", self.language)
        except SarvamUnavailable:
            await self.say(TEXT["unavailable"][self.language])
            return
        if not heard:
            await self.say(TEXT["not_heard"][self.language])
            return
        self.silences = 0
        await self.say(await call_agent_service.phone_reply(self.id, self.language, heard[:1000], caller=self.caller))

    def key(self, digit: str) -> None:
        self.silences = 0
        if digit == "#":
            self.language = NEXT_LANGUAGE[self.language]
            prepare_soon(self.language)
        if digit.isdigit() and digit != "0":
            work = call_agent_service.phone_key(self.id, self.language, digit, self.caller)
            if work is case_flow.QUIET:
                self.do(self._keep_listening())
                return
            if work:
                self.do(self._work(work))
                return
        text = {"#": greeting(self.language), "0": TEXT["help"][self.language]}.get(digit, self.last)
        self.do(self._interrupt(text))

    async def _interrupt(self, text: str) -> None:
        await self.send("clearAudio")
        await self.say(text)

    async def _work(self, work) -> None:
        await self.send("clearAudio")
        await self.say(await work())

    async def _keep_listening(self) -> None:
        """Stops the voice while the farmer types a number."""
        await self.send("clearAudio")
        self.played(str(self.turn))

    def hear(self, payload: str) -> None:
        if self.listening:
            sound = self.ear.feed(base64.b64decode(payload))
            if sound:
                self.do(self.reply_to(sound))

    def end(self) -> None:
        self._stop_tasks()
        if self.id:
            call_agent_service.forget_phone(self.id)


async def run(call: Call) -> None:
    """Handles one connected call until either side ends it."""
    try:
        while True:
            try:
                message = json.loads(await call.socket.receive_text())
                event = message.get("event")
                if event == "start":
                    if call.stream:
                        continue
                    call.id = call.id or message["start"]["callId"]
                    call.stream = message["start"]["streamId"]
                    prepare_soon(call.language)
                    call.caller = str(message["start"].get("from") or "")[:20]
                    call.do(call.say(greeting(call.language)))
                elif not call.stream:
                    continue
                elif event == "media":
                    call.hear(message["media"]["payload"])
                elif event == "playedStream":
                    call.played(str(message.get("name")))
                elif event == "dtmf":
                    call.key(str((message.get("dtmf") or {}).get("digit") or message.get("digit") or ""))
            except (ValueError, KeyError, TypeError, AttributeError, binascii.Error) as exc:
                log.warning("unreadable phone message error=%s", type(exc).__name__)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        call.end()


@router.websocket("/stream")
async def stream(socket: WebSocket, ticket: str = ""):
    made = tickets.pop(ticket, None)  # each ticket opens one call, once
    if made is None or time.monotonic() - made > TICKET_SECONDS:
        await socket.close(code=1008)
        return
    await socket.accept()
    await run(Call(socket))
