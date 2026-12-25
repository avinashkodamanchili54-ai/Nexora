"""Incoming phone calls through Exotel, using only ordinary call steps (no live audio).

Exotel plays our sound (Gather), records the farmer (Voicemail) and hands us the recording (Passthru).
Sarvam understands the recording and our agent decides every answer. Recordings also stay in Exotel.
Exotel does not sign these requests, so every address contains a secret.
"""

import asyncio
import hashlib
import hmac
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, Optional
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse

from app.routers.vobiz_phone import public_url
from app.services.call_agent_service import TEXT, call_agent_service
from app.services.phone_ear import as_wav
from app.services.phone_voice import phone_mp3, phone_pcm, prepare_soon, speech
from app.services.sarvam_service import SarvamUnavailable, sarvam_service

log = logging.getLogger("call_agent")

WAIT_SECONDS = 3.5  # Exotel gives Gather 5 seconds; the others are not documented
CALL_SECONDS = 30 * 60
MAX_SILENCES = 2
MAX_TURNS = 30
MAX_RECORDING = 5_000_000
SPEECH_BYTES = 28 * 16_000  # Sarvam accepts up to 30 seconds
DOWNLOAD_TRIES = 6
RECORDING_HOSTS = (".exotel.com", ".exotel.in")
NEXT_LANGUAGE = {"te": "hi", "hi": "en", "en": "te"}


@dataclass
class Call:
    language: str = "te"
    text: str = ""
    audio: str = ""
    silences: int = 0
    turns: int = 0
    over: bool = False
    task: Optional[asyncio.Task] = None
    used: float = field(default_factory=time.monotonic)


calls: Dict[str, Call] = {}
sounds: Dict[str, tuple] = {}


def path_secret() -> str:
    secret = os.getenv("PHONE_TOOL_SECRET", "").strip()
    return hmac.new(secret.encode(), b"exotel", hashlib.sha256).hexdigest()[:40] if len(secret) >= 32 else ""


def _allowed(secret: str) -> None:
    good = path_secret()
    if not good or not public_url():
        raise HTTPException(status_code=503, detail="Exotel is not set up.")
    if not hmac.compare_digest(good.encode(), secret.encode()):
        raise HTTPException(status_code=404, detail="Not found.")


router = APIRouter(prefix="/exotel/{secret}", tags=["Exotel"], dependencies=[Depends(_allowed)])


def _sid(request: Request) -> str:
    sid = request.query_params.get("CallSid", "")
    if not re.fullmatch(r"[\w-]{1,64}", sid):
        raise HTTPException(status_code=422, detail="No call id.")
    return sid


def _call(sid: str) -> Call:
    now = time.monotonic()
    for old in [k for k, c in calls.items() if now - c.used > CALL_SECONDS]:
        calls.pop(old)
        call_agent_service.forget_phone(old)
    for old in [k for k, (made, _) in sounds.items() if now - made > CALL_SECONDS]:
        sounds.pop(old)
    call = calls.setdefault(sid, Call())
    call.used = now
    return call


async def _speak(call: Call, text: str) -> None:
    call.text, call.audio = text, ""
    call.audio = await _sound(text, call.language)


async def _sound(text: str, language: str) -> str:
    """Returns the address of the spoken sentence, or nothing if the voice failed."""
    voice = await speech(text, language)
    data = await phone_mp3(voice) if voice else b""
    if not data:
        return ""
    name = uuid.uuid4().hex
    sounds[name] = (time.monotonic(), data)
    return f"{public_url()}/exotel/{path_secret()}/audio/{name}.mp3"


async def _download(url: str) -> bytes:
    """Fetches a recording, only from Exotel. The file can take a few seconds to appear."""
    parts = urlparse(url)
    if parts.scheme != "https" or not (parts.hostname or "").endswith(RECORDING_HOSTS):
        log.error("recording address refused host=%s", parts.hostname)
        return b""
    login = (os.getenv("EXOTEL_API_KEY", "").strip(), os.getenv("EXOTEL_API_TOKEN", "").strip())
    async with httpx.AsyncClient(auth=login if all(login) else None, timeout=8) as client:
        for _ in range(DOWNLOAD_TRIES):
            status = 0
            try:
                async with client.stream("GET", url) as response:
                    status = response.status_code
                    if status == 200:
                        data = b""
                        async for part in response.aiter_bytes():
                            data += part
                            if len(data) > MAX_RECORDING:
                                return b""
                        if data:
                            return data
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
    log.error("recording not available status=%s", status)
    return b""


async def _answer(sid: str, call: Call, url: str) -> None:
    try:
        recording = await _download(url) if url else b""
        if url and not recording:
            return await _speak(call, TEXT["unavailable"][call.language])
        pcm = (await phone_pcm(recording))[:SPEECH_BYTES] if recording else b""
        heard = await sarvam_service.transcribe(as_wav(pcm), "audio/wav", call.language) if pcm else ""
    except SarvamUnavailable:
        return await _speak(call, TEXT["unavailable"][call.language])
    if not heard:
        call.silences += 1
        call.over = call.silences >= MAX_SILENCES
        return await _speak(call, TEXT["not_heard"][call.language])
    call.silences = 0
    call.language = getattr(heard, "language", "") or call.language   # answer in the language just spoken
    await _speak(call, await call_agent_service.phone_reply(sid, call.language, heard[:1000]))


async def _wait_for(call: Call) -> bool:
    """Waits a little for the answer. True when it is ready."""
    if call.task is None:
        return True
    done, _ = await asyncio.wait({call.task}, timeout=WAIT_SECONDS)
    if not done:
        return False
    if call.task.exception():
        log.error("exotel turn failed error=%s", type(call.task.exception()).__name__)
        call.audio = ""
    call.task = None
    return True


def _branch(second: bool) -> Response:
    """Exotel's Passthru picks its next step from the status: 200 is choice A, 302 is choice B."""
    return Response(status_code=302 if second else 200)


@router.get("/say")
async def say(request: Request):
    """Gather asks what to play."""
    call = _call(_sid(request))
    if not call.text and call.task is None:
        prepare_soon(call.language)
        call.task = asyncio.create_task(_speak(call, TEXT["greeting"][call.language]))
    ready = await _wait_for(call)
    prompt = {"audio_url": call.audio} if ready and call.audio else {"text": TEXT["unavailable"]["en"]}
    return {"gather_prompt": prompt, "max_input_digits": 1, "finish_on_key": "", "input_timeout": 1, "repeat_menu": 0}


@router.get("/key")
async def key(request: Request):
    """After Gather. A key was pressed: play something else (302). No key: record the farmer (200)."""
    call = _call(_sid(request))
    digit = request.query_params.get("digits", "").strip('" ')
    if digit == "1":
        call.language = NEXT_LANGUAGE[call.language]
        prepare_soon(call.language)
        await _speak(call, TEXT["greeting"][call.language])
    elif digit == "0":
        await _speak(call, TEXT["help"][call.language])
    return _branch(bool(re.fullmatch(r"[0-9*]", digit)))


@router.get("/heard")
async def heard(request: Request):
    """After Voicemail. Starts working on the recording. 302 means hang up."""
    sid = _sid(request)
    call = _call(sid)
    if call.task is None:
        call.turns += 1
        if call.turns > MAX_TURNS:
            return _branch(True)
        call.task = asyncio.create_task(_answer(sid, call, request.query_params.get("RecordingUrl", "").strip()))
    return _branch(False)


@router.get("/wait", response_class=PlainTextResponse)
async def wait(request: Request):
    """Greeting: 'please wait'. Exotel does not say it sends the call id here, so Telugu is the default."""
    call = calls.get(request.query_params.get("CallSid", ""))
    language = call.language if call else "te"
    return await _sound(TEXT["wait"][language], language) or TEXT["wait"]["en"]


@router.get("/ready")
async def ready(request: Request):
    """Gives the answer time to arrive. 302 means hang up."""
    call = _call(_sid(request))
    await _wait_for(call)
    return _branch(call.over)


@router.get("/audio/{name}.mp3")
def audio(name: str):
    if name not in sounds:
        raise HTTPException(status_code=404, detail="Not found.")
    return Response(sounds[name][1], media_type="audio/mpeg")
