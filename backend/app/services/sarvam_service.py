"""Thin wrapper around the Sarvam SDK. Never logs keys, audio or what was said."""

import logging
import os
from typing import List, Optional

import httpx
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError

import app.config  # noqa: F401  (loads backend/.env)

log = logging.getLogger("call_agent")

CHAT_MODEL = os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b").strip()
STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4").strip()
LANGUAGE_CODES = {"te": "te-IN", "hi": "hi-IN", "en": "en-IN"}


class Heard(str):
    """What was said, with the language it was said in ("" when that is not sure)."""

    language: str = ""


class SarvamUnavailable(Exception):
    """The service could not answer. The caller must fall back to a fixed message."""


class SarvamService:
    def __init__(self) -> None:
        self._client: Optional[AsyncSarvamAI] = None

    def is_configured(self) -> bool:
        return bool(os.getenv("SARVAM_API_KEY", "").strip())

    def _get_client(self) -> AsyncSarvamAI:
        if not self.is_configured():
            raise SarvamUnavailable("not_configured")
        if self._client is None:
            self._client = AsyncSarvamAI(
                api_subscription_key=os.environ["SARVAM_API_KEY"].strip(), timeout=15.0
            )
        return self._client

    async def _call(self, name: str, make_request):
        try:
            return await make_request(self._get_client())
        except ApiError as exc:
            # 402 = credit finished, 403 = bad key. Both need a person to fix them.
            level = logging.ERROR if exc.status_code in (402, 403) else logging.WARNING
            log.log(level, "sarvam %s failed status=%s", name, exc.status_code)
            raise SarvamUnavailable(f"status_{exc.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("sarvam %s failed error=%s", name, type(exc).__name__)
            raise SarvamUnavailable(type(exc).__name__) from exc

    async def chat(self, messages: List[dict], tools: Optional[List[dict]] = None, must_use: str = ""):
        """Returns the assistant message object (content and tool_calls)."""
        choice = {"type": "function", "function": {"name": must_use}} if must_use else "auto"
        extra = {"tools": tools, "tool_choice": choice} if tools else {}
        response = await self._call("chat", lambda client: client.chat.completions(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=500,
            reasoning_effort=None,  # off: a caller is waiting
            request_options={"timeout_in_seconds": 12, "max_retries": 1},
            **extra,
        ))
        if not response.choices:
            raise SarvamUnavailable("empty_response")
        return response.choices[0].message

    async def transcribe(self, audio: bytes, content_type: str, language: str) -> str:
        """The service finds the language itself. Told "Telugu", it wrote English questions down as Telugu.

        One or two words are not enough to find a language, so those are heard again in the language of the call.
        """
        response = await self._stt(audio, content_type, "unknown")
        heard = Heard((response.transcript or "").strip())
        found = {code: ours for ours, code in LANGUAGE_CODES.items()}.get(getattr(response, "language_code", None) or "", "")
        if heard and found != language and (not found or len(heard.split()) < 3):
            response = await self._stt(audio, content_type, LANGUAGE_CODES[language])
            return Heard((response.transcript or "").strip())
        heard.language = found
        return heard

    async def _stt(self, audio: bytes, content_type: str, code: str):
        extension = content_type.split("/")[-1]
        return await self._call("stt", lambda client: client.speech_to_text.transcribe(
            file=(f"speech.{extension}", audio, content_type),
            model=STT_MODEL,
            mode="transcribe",
            language_code=code,
            request_options={"timeout_in_seconds": 15, "max_retries": 1},
        ))


sarvam_service = SarvamService()
