"""Speech for phone calls, shared by every phone company we connect to."""

import asyncio
import logging
from typing import Dict, Optional, Set, Tuple

import numpy as np

from app.services import case_flow
from app.services.call_agent_service import TEXT
from app.services.voice_service import voice_service

log = logging.getLogger("call_agent")

VOICE_SECONDS = 12
SPEED = "+25%"  # 1.25 times the normal voice, which farmers found too slow
SLOW = ("poisoning", "self_harm", "help")  # life-saving steps and phone numbers stay at normal speed
# "Speak now": a fifth of a second at 880 Hz, soft at both ends, in whole 200 ms blocks for Exotel.
_t = np.arange(1600) / 8000
BEEP = (np.sin(2 * np.pi * 880 * _t) * np.minimum(1, np.minimum(_t, 0.2 - _t) / 0.02) * 6000).astype("<i2").tobytes()
# "I heard you, I am thinking": a soft short tick, padded to one whole 200 ms block.
_tick = np.sin(2 * np.pi * 1100 * _t[:320]) * np.exp(-_t[:320] / 0.008) * 7000
TICK = np.concatenate([_tick, np.zeros(1280)]).astype("<i2").tobytes()
fixed_audio: Dict[Tuple[str, str], bytes] = {}
background: Set[asyncio.Task] = set()


def greeting(language: str) -> str:
    """What a call opens with. The invitation to speak comes last, because the farmer answers whatever is said last."""
    return f'{TEXT["greeting"][language]} {case_flow.SAY["hint"][language]} {TEXT["speak_now"][language]}'


def _speed(text: str, language: str) -> str:
    return "+0%" if any(text == TEXT[name].get(language) for name in SLOW) else SPEED


async def speech(text: str, language: str) -> Optional[bytes]:
    """Speech for a sentence. Fixed sentences are kept, because emergencies must not wait."""
    if (language, text) in fixed_audio:
        return fixed_audio[language, text]
    try:
        data = await asyncio.wait_for(voice_service.synthesize(text, language, _speed(text, language)), VOICE_SECONDS)
    except Exception as exc:  # the free voice service is unofficial and can fail in many ways
        log.error("voice failed error=%s", type(exc).__name__)
        return None
    if data and (text == greeting(language) or any(text == sentence[language] for sentence in TEXT.values())):
        fixed_audio[language, text] = data
    return data or None


async def _prepare(language: str) -> None:
    for name in ("poisoning", "self_harm", "unavailable", "not_heard", "chemical", "help", "wait"):
        await speech(TEXT[name][language], language)


def prepare_soon(language: str) -> None:
    task = asyncio.create_task(_prepare(language))
    background.add(task)
    task.add_done_callback(background.discard)


async def _ffmpeg(sound: bytes, *output: str) -> bytes:
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "8000", *output, "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    return (await process.communicate(sound))[0]


async def phone_pcm(sound: bytes) -> bytes:
    """Any sound file to the raw sound a phone line uses: 8 kHz, 16-bit, one channel. Needs ffmpeg."""
    return await _ffmpeg(sound, "-f", "s16le")


async def phone_mp3(sound: bytes) -> bytes:
    """The same, as a small MP3 file."""
    return await _ffmpeg(sound, "-b:a", "16k", "-f", "mp3")
