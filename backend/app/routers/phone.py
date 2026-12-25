"""The one address Sarvam Voice Agents calls during a phone call.

Sarvam answers the phone, listens and speaks. For every farmer turn it sends the call
transcript here, and this returns the sentence to speak, after all our safety checks.
"""

import asyncio
import hmac
import json
import logging
import os
import re
from typing import Any, List, Optional, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from app.services.call_agent_service import TEXT, CallError, call_agent_service

log = logging.getLogger("call_agent")
router = APIRouter(prefix="/phone", tags=["Phone"])

ANSWER_SECONDS = 12  # the caller hears silence while we think. Set "Max wait" in Sarvam to 15.
MIN_SECRET = 32
_FARMER = {"user", "caller", "customer", "human", "farmer"}
_AGENT = {"agent", "assistant", "bot", "ai", "system", "tool"}
_LINE = re.compile(r"^\W*(" + "|".join(sorted(_FARMER | _AGENT)) + r")\b\W*:\s*(.*)$", re.I)


class PhoneTurn(BaseModel):
    call_id: str = Field(min_length=1, max_length=200)
    transcript: Any
    language: str = Field(default="", max_length=40)


def _check_secret(authorization: Optional[str] = Header(None)) -> None:
    secret = os.getenv("PHONE_TOOL_SECRET", "").strip()
    if len(secret) < MIN_SECRET:
        raise HTTPException(status_code=503, detail="PHONE_TOOL_SECRET is missing or too short.")
    given = (authorization or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(given.encode(), secret.encode()):
        raise HTTPException(status_code=401, detail="Wrong or missing token.")


def _turns(transcript: Any) -> List[Tuple[str, str]]:
    """(speaker, words) pairs. Sarvam does not document the format, so a list or 'User: ...' lines both work."""
    if isinstance(transcript, str):
        try:
            transcript = json.loads(transcript)
        except ValueError:
            turns: List[Tuple[str, str]] = []
            for line in transcript.splitlines():
                match = _LINE.match(line)
                if match:
                    turns.append((match[1].lower(), match[2].strip()))
                elif turns and line.strip():
                    turns[-1] = (turns[-1][0], f"{turns[-1][1]} {line.strip()}")
            return turns
    if isinstance(transcript, dict):
        transcript = next((v for v in transcript.values() if isinstance(v, list)), [])
    if not isinstance(transcript, list):
        return []
    turns = []
    for item in transcript:
        if isinstance(item, dict):
            who = item.get("role") or item.get("speaker") or ""
            words = item.get("content") or item.get("text") or item.get("message") or ""
            if isinstance(words, str):
                turns.append((str(who).lower(), words.strip()))
    return turns


def last_question(transcript: Any) -> str:
    """What the farmer has said since the agent last spoke to them."""
    said: List[str] = []
    for who, words in reversed(_turns(transcript)):
        if who in _FARMER:
            if words:
                said.insert(0, words)
        elif said:
            break
    return " ".join(said)[-1000:]


def language_of(text: str, name: str) -> str:
    """The script the farmer's words are written in wins, because callers change language mid-call."""
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    name = name.strip().lower()
    return "hi" if name.startswith("hi") else "en" if name.startswith("en") else "te"


@router.post("/answer", dependencies=[Depends(_check_secret)])
async def answer(turn: PhoneTurn):
    question = last_question(turn.transcript)
    language = language_of(question, turn.language)
    if not question:
        # The shape only. Never log what was said.
        log.warning("phone transcript had no farmer words type=%s", type(turn.transcript).__name__)
        return {"reply": TEXT["not_heard"][language], "outcome": "not_heard"}
    try:
        result = await asyncio.wait_for(call_agent_service.phone_turn(turn.call_id, language, question), ANSWER_SECONDS)
    except (CallError, asyncio.TimeoutError) as exc:
        log.warning("phone turn failed error=%s", type(exc).__name__)
        return {"reply": TEXT["unavailable"][language], "outcome": "unavailable"}
    return {"reply": result["reply"], "outcome": result["outcome"]}
