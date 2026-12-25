import asyncio
from typing import Optional

from fastapi import APIRouter, Header, HTTPException

from app.models.schemas import AssistantChatRequest, AssistantChatResponse
from app.routers.auth import _get_current_user
from app.services import field_answer_service, field_monitor
from app.services.assistant_service import assistant_service, suggested_questions
from app.services.web_agent_service import LANGUAGE_NAMES, web_agent_service

router = APIRouter(prefix="/api/assistant", tags=["Krishi Sakhi Assistant"])


async def _agent_reply(payload: AssistantChatRequest, user: dict) -> Optional[AssistantChatResponse]:
    """Answer through the real agent, which can look things up and act, or None to fall back.

    The chat page used to run on keyword matching over fixed templates: it could answer a little
    and do nothing. A signed-in farmer now gets the same agent the microphone talks to, so asking
    here and asking out loud give the same answer from the same facts.

    Returns None rather than raising when the agent cannot help, so the older service still
    answers instead of the farmer getting an error.
    """
    language = payload.language if payload.language in LANGUAGE_NAMES else "en"
    profile = ", ".join(part for part in (
        f"crop {payload.crop}" if payload.crop else "",
        f"stage {payload.growth_stage}" if payload.growth_stage else "",
        f"at {payload.location}" if payload.location else "",
        f"last diagnosis {payload.latest_diagnosis}" if payload.latest_diagnosis else "",
    ) if part) or "No farm details given."

    session = web_agent_service.start(user, language, profile)
    try:
        result = await web_agent_service.turn(session, payload.message)
    except Exception:            # the page must still answer if the agent cannot
        return None
    finally:
        web_agent_service.end(session.session_id, user.get("user_id", ""))

    reply = result.get("reply") or ""
    if not reply or result.get("outcome") == "unavailable":
        return None
    # An action belongs to the microphone, which can open a camera. Typed chat cannot, so the
    # farmer is pointed at the scanner instead of being promised something that will not happen.
    if result.get("action"):
        reply = f"{reply}\n\n{_SCAN_HINT.get(language, _SCAN_HINT['en'])}"
    return AssistantChatResponse(
        reply=reply,
        language=result.get("language", language),
        provider="krishi-agent",
        suggested_questions=suggested_questions(language),
    )


_SCAN_HINT = {
    "en": "Open the Leaf Scanner to take the photo.",
    "te": "ఫోటో తీయడానికి లీఫ్ స్కానర్ తెరవండి.",
    "hi": "फोटो लेने के लिए लीफ स्कैनर खोलें।",
    "ta": "புகைப்படம் எடுக்க இலை ஸ்கேனரைத் திறக்கவும்.",
    "kn": "ಫೋಟೋ ತೆಗೆಯಲು ಎಲೆ ಸ್ಕ್ಯಾನರ್ ತೆರೆಯಿರಿ.",
}


def _satellite_reply(payload: AssistantChatRequest, language: str, user: Optional[dict]) -> str:
    ring = [(p.lon, p.lat) for p in payload.boundary]
    if user and (ring or (payload.lat is not None and payload.lon is not None)):
        saved = field_monitor.saved_result_at(user["user_id"], payload.lat, payload.lon, ring)
        if saved:
            return field_answer_service.describe(saved, language, payload.location)
    return field_answer_service.answer(language, ring, payload.lat, payload.lon, payload.location, bool(user))


@router.post("/chat", response_model=AssistantChatResponse)
async def chat_with_assistant(payload: AssistantChatRequest,
                              authorization: Optional[str] = Header(None)):
    if field_answer_service.is_satellite_question(payload.message):
        try:
            asking = _get_current_user(authorization)
        except HTTPException:
            asking = None
        language = payload.language if payload.language in field_answer_service.TEXT else "en"
        return AssistantChatResponse(
            # In a thread: a first read takes about half a minute, and everyone else would wait for it.
            reply=await asyncio.to_thread(_satellite_reply, payload, language, asking),
            language=language,
            provider="satellite-data",
            suggested_questions=suggested_questions(language),
        )
    try:
        user = _get_current_user(authorization)
    except HTTPException:
        user = None
    if user:
        answered = await _agent_reply(payload, user)
        if answered is not None:
            return answered
    return assistant_service.reply(payload)
