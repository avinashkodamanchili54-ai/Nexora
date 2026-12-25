"""Phone calls through Twilio, using only what its free trial allows: Gather (speech) and Play.

Twilio turns speech into text and plays our audio. Our own agent decides every answer.
Twilio waits only 5 seconds, so a slow answer is collected through /twilio/wait.
"""

import asyncio
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import Gather, VoiceResponse

from app.services.call_agent_service import TEXT, call_agent_service
from app.services.sarvam_service import LANGUAGE_CODES
from app.services.phone_voice import fixed_audio, prepare_soon as _prepare_soon, speech as _voice  # noqa: F401

router = APIRouter(prefix="/twilio", tags=["Twilio"])

REPLY_SECONDS = 3.5  # leaves time for the tunnel
CALL_SECONDS = 30 * 60
MAX_SILENCES = 2
NEXT_LANGUAGE = {"te": "hi", "hi": "en", "en": "te"}


@dataclass
class Call:
    language: str = "te"
    last_text: str = ""
    silences: int = 0
    task: Optional[asyncio.Task] = None
    audio: Dict[str, bytes] = field(default_factory=dict)
    used: float = field(default_factory=time.monotonic)


calls: Dict[str, Call] = {}


def public_url() -> str:
    return os.getenv("PHONE_PUBLIC_URL", "").strip().rstrip("/")


async def _form(request: Request) -> dict:
    """Refuses anything that Twilio did not sign with this account's token."""
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    if not token or not public_url():
        raise HTTPException(status_code=503, detail="Twilio is not set up.")
    form = dict(await request.form())
    query = f"?{request.url.query}" if request.url.query else ""
    signature = request.headers.get("X-Twilio-Signature", "")
    if not RequestValidator(token).validate(f"{public_url()}{request.url.path}{query}", form, signature):
        raise HTTPException(status_code=403, detail="Not signed by Twilio.")
    if not form.get("CallSid"):
        raise HTTPException(status_code=422, detail="No call id.")
    return form


def _call(sid: str) -> Call:
    now = time.monotonic()
    for old in [k for k, c in calls.items() if now - c.used > CALL_SECONDS]:
        calls.pop(old)
    call = calls.setdefault(sid, Call())
    call.used = now
    return call


def _xml(response: VoiceResponse) -> Response:
    return Response(str(response), media_type="application/xml")


async def _make(sid: str, language: str, fixed: str, said: str) -> Tuple[str, Optional[bytes]]:
    text = fixed or await call_agent_service.phone_reply(sid, language, said)
    return text, await _voice(text, language)


def _gather(call: Call) -> Gather:
    return Gather(
        input="speech dtmf", language=LANGUAGE_CODES[call.language], timeout=6, speech_timeout="2", num_digits=1,
        finish_on_key="", action_on_empty_result=True, action=f"{public_url()}/twilio/answer", method="POST",
    )


async def _reply(sid: str, call: Call, fixed: str = "", said: str = "") -> Response:
    """Start making the reply unless one is being made, then send it, or ask Twilio to look again."""
    if call.task is None:
        call.task = asyncio.create_task(_make(sid, call.language, fixed, said))
    done, _ = await asyncio.wait({call.task}, timeout=REPLY_SECONDS)
    response = VoiceResponse()
    if not done:
        response.pause(length=1)
        response.redirect(f"{public_url()}/twilio/wait", method="POST")
        return _xml(response)
    (call.last_text, data), call.task = call.task.result(), None
    gather = _gather(call)
    if data:
        name = uuid.uuid4().hex
        call.audio = {name: data}
        gather.play(f"{public_url()}/twilio/audio/{sid}/{name}.mp3")
    else:
        gather.say(TEXT["unavailable"]["en"], language="en-IN")
    response.append(gather)
    return _xml(response)


@router.post("/start")
async def start(form: dict = Depends(_form)):
    call = _call(form["CallSid"])
    _prepare_soon(call.language)
    return await _reply(form["CallSid"], call, TEXT["greeting"][call.language])


@router.post("/answer")
async def answer(form: dict = Depends(_form)):
    sid = form["CallSid"]
    call = _call(sid)
    key, said = form.get("Digits", ""), form.get("SpeechResult", "").strip()[:1000]
    if not key and not said:
        call.silences += 1
        if call.silences >= MAX_SILENCES:  # do not use up free minutes on an empty line
            calls.pop(sid, None)
            response = VoiceResponse()
            response.hangup()
            return _xml(response)
        return await _reply(sid, call, TEXT["not_heard"][call.language])
    call.silences = 0
    if key == "#":
        call.language = NEXT_LANGUAGE[call.language]
        _prepare_soon(call.language)
        return await _reply(sid, call, TEXT["greeting"][call.language])
    if key == "0":
        return await _reply(sid, call, TEXT["help"][call.language])
    if key:
        return await _reply(sid, call, call.last_text or TEXT["greeting"][call.language])
    return await _reply(sid, call, said=said)


@router.post("/wait")
async def wait(form: dict = Depends(_form)):
    call = _call(form["CallSid"])
    return await _reply(form["CallSid"], call, call.last_text or TEXT["not_heard"][call.language])


@router.get("/audio/{sid}/{name}.mp3")
def audio(sid: str, name: str):
    data = calls[sid].audio.get(name) if sid in calls else None
    if not data:
        raise HTTPException(status_code=404, detail="Not found.")
    return Response(data, media_type="audio/mpeg")
