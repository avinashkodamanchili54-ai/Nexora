"""Phone calls through Vobiz, an Indian phone company, using live audio.

Vobiz only carries the sound. Sarvam understands the speech, and our agent decides every answer.
The farmer's sound is kept in memory for one sentence and never saved.
"""

import re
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
from typing import List, Dict, Optional
from xml.sax.saxutils import escape

from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect

from app.data import alert_store
from app.data.store import DatabaseUnavailable
from app.services import alert_calls, case_flow, farm_context, spoken_language
from app.services.call_agent_service import TEXT, call_agent_service
from app.services.phone_ear import END_MS, END_YES_NO_MS, Ear, as_wav
from app.services.phone_voice import BEEP, TICK, fixed_audio, greeting, phone_pcm, prepare_soon, speech
from app.services.sarvam_service import SarvamUnavailable, sarvam_service

log = logging.getLogger("call_agent")
router = APIRouter(prefix="/vobiz", tags=["Vobiz"])

TICKET_SECONDS = 60
SILENCE_SECONDS = 15
MAX_SILENCES = 3
NEWS_SECONDS = 1.5  # silence at the start of a call, so it is short
TICK_SECONDS = 0.8
LONG_THINKING = 8  # seconds of ticking before "please wait" is said once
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


def in_two(text: str) -> List[str]:
    """The first sentence or two, and the rest. Short answers stay whole."""
    if len(text) < 160:
        return [text]
    for end in re.finditer(r"[.?!।] +", text):
        if end.start() >= 40:
            return [text[:end.start() + 1], text[end.end():]] if text[end.end():].strip() else [text]
    return [text]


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
        self.ticking: Optional[asyncio.Task] = None
        self.news: Optional[dict] = None   # farm news offered and not yet answered
        self.thinking = 0   # the turn being thought about, or 0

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

    async def _play(self, pcm: bytes) -> None:
        for n in range(0, len(pcm), self.chunk):
            media = {"contentType": "audio/x-l16", "sampleRate": 8000, "payload": base64.b64encode(pcm[n:n + self.chunk]).decode()}
            await self.send("playAudio", media=media)

    def think_aloud(self) -> None:
        """Tick, tick, tick until the answer is spoken, so the farmer knows we are working and does not hang up."""
        self.thinking = self.turn
        self.ticking = asyncio.create_task(self._safely(self._tick(self.turn)))

    async def _tick(self, turn: int) -> None:
        # Ends by itself, never cancelled: a message cut in half would break the call.
        started, told = time.monotonic(), False
        while self.thinking == turn:
            wait = fixed_audio.get((self.language, TEXT["wait"][self.language]))
            if wait and not told and time.monotonic() - started >= LONG_THINKING:
                told = True
                pcm = await phone_pcm(wait)
                if self.thinking == turn:
                    await self._play(pcm)
                    await asyncio.sleep(len(pcm) / 16000)
                continue
            await self._play(TICK)
            await asyncio.sleep(TICK_SECONDS)

    def _stop_tasks(self) -> None:
        self.thinking = 0
        for task in (self.task, self.timer):
            if task and task is not asyncio.current_task():
                task.cancel()

    async def say(self, text: str, answer: bool = False) -> None:
        self.last = text
        # A long answer is made in two parts at the same time, so the farmer hears the first while the second is finished.
        # Fixed sentences, emergencies above all, stay whole: their sound is made in advance and starts at once.
        fixed = any(text == sentence.get(self.language) for sentence in TEXT.values())
        parts = in_two(text) if answer and not fixed else [text]
        voices = [asyncio.create_task(self._pcm(part)) for part in parts]
        length = 0
        try:
            for i, voice in enumerate(voices):
                pcm = await voice
                if not pcm and i:
                    pcm = await self._pcm(TEXT["unavailable"][self.language])   # never let half a medicine answer sound complete
                if not pcm:
                    log.error("no voice for a reply")
                    await self.send("stop")
                    return
                self.thinking = 0
                await self._play(pcm)
                length += len(pcm)
            # Sound sent before this point is not heard, so a beep tells the farmer when to start.
            await self._play(BEEP)
            length += len(BEEP)
        finally:
            for voice in voices:
                voice.cancel()
        await self.send("checkpoint", name=str(self.turn))
        # Vobiz says when it finished playing. If that message is lost, carry on anyway.
        self.timer = asyncio.create_task(self._played_anyway(self.turn, length / 16000 + 3))

    async def open(self) -> None:
        """The first words of the call."""
        self.news = await self._news()
        await self.say(self._opening(), answer=bool(self.news))

    def _opening(self) -> str:
        """Farm news is offered, never pushed: the farmer rang to ask something."""
        if not self.news:
            return greeting(self.language)
        return f'{TEXT["greeting"][self.language]} {alert_calls.TEXT[self.language]["offer"]} {TEXT["press"][self.language]}'

    async def _answer_offer(self, wanted: bool) -> None:
        news, self.news = self.news, None
        if wanted and news["language"] != self.language:   # they changed the language after the offer
            news = await self._news() or news
        if not wanted:   # still unread, so it is offered again on the next call
            await self.say(TEXT["speak_now"][self.language])
            return
        call_agent_service.begin_with(self.id, self.language, self.caller, news["words"])
        await self.say(f'{news["words"]} {TEXT["speak_now"][self.language]}', answer=True)
        try:
            await asyncio.to_thread(alert_store.told, news["user_id"], news["ids"])
        except DatabaseUnavailable:
            pass   # they hear it once more next time

    async def _news(self) -> Optional[dict]:
        """Farm alerts this farmer has not read or heard. A slow database must not leave them in silence."""
        phone = re.sub(r"\D", "", self.caller)[-10:]
        if len(phone) != 10:
            return None
        asyncio.ensure_future(farm_context.ready(phone=phone))   # ready before the first question
        try:
            language = self.language
            news = await asyncio.wait_for(asyncio.to_thread(alert_calls.news_for, phone, language), NEWS_SECONDS)
            return {**news, "language": language} if news else None
        except Exception as exc:
            log.warning("news not looked up error=%s", type(exc).__name__)
            return None

    async def _pcm(self, text: str) -> bytes:
        mp3 = await speech(text, self.language)
        return await phone_pcm(mp3) if mp3 else b""

    async def _played_anyway(self, turn: int, seconds: float) -> None:
        await asyncio.sleep(seconds)
        self.played(str(turn))

    def played(self, name: str) -> None:
        if name != str(self.turn) or self.listening:
            return
        self.ear.reset()
        self.ear.end_ms = END_YES_NO_MS if self.news or call_agent_service.wants_yes_or_no(self.id) else END_MS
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
        self.think_aloud()
        try:
            heard = await sarvam_service.transcribe(as_wav(sound), "audio/wav", self.language)
        except SarvamUnavailable:
            await self.say(TEXT["unavailable"][self.language])
            return
        if not heard:
            await self.say(TEXT["not_heard"][self.language])
            return
        self.silences = 0
        if self.news:
            wanted = alert_calls.wants_news(heard)
            if wanted is not None:
                await self._answer_offer(wanted)
                return
            self.news = None   # they asked their question straight away
        spoken = getattr(heard, "language", "") or self.language
        spoken = spoken_language.follow(heard, spoken, NEXT_LANGUAGE)
        if spoken != self.language:   # the farmer changed language, so the voice and the answers change with them
            self.language = spoken
            prepare_soon(spoken)
        await self.say(await call_agent_service.phone_reply(self.id, self.language, heard[:1000], caller=self.caller), answer=True)

    def key(self, digit: str) -> None:
        self.silences = 0
        if digit == "#":
            self.language = NEXT_LANGUAGE[self.language]
            prepare_soon(self.language)
        if self.news and digit in ("1", "2"):
            self.do(self._offer_key(digit == "1"))
            return
        if digit.isdigit() and digit != "0":
            work = call_agent_service.phone_key(self.id, self.language, digit, self.caller)
            if work is case_flow.QUIET:
                self.do(self._keep_listening())
                return
            if work:
                self.do(self._work(work))
                return
        text = {"#": self._opening(), "0": TEXT["help"][self.language]}.get(digit, self.last)
        self.do(self._interrupt(text))

    async def _offer_key(self, wanted: bool) -> None:
        await self.send("clearAudio")
        await self._answer_offer(wanted)

    async def _interrupt(self, text: str) -> None:
        await self.send("clearAudio")
        await self.say(text)

    async def _work(self, work) -> None:
        await self.send("clearAudio")
        self.think_aloud()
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
    started = time.monotonic()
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
                    log.info("started caller_number=%s", "yes" if call.caller else "no")
                    call.do(call.open())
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
        log.info("ended seconds=%.0f", time.monotonic() - started)


@router.websocket("/stream")
async def stream(socket: WebSocket, ticket: str = ""):
    made = tickets.pop(ticket, None)  # each ticket opens one call, once
    if made is None or time.monotonic() - made > TICKET_SECONDS:
        await socket.close(code=1008)
        return
    await socket.accept()
    await run(Call(socket))
