from typing import Optional

from fastapi import APIRouter, Header, HTTPException

from app.models.schemas import AssistantChatRequest, AssistantChatResponse
from app.routers.auth import _get_current_user
from app.services import field_answer_service
from app.services.assistant_service import assistant_service, suggested_questions

router = APIRouter(prefix="/api/assistant", tags=["Krishi Sakhi Assistant"])


@router.post("/chat", response_model=AssistantChatResponse)
def chat_with_assistant(payload: AssistantChatRequest, authorization: Optional[str] = Header(None)):
    if field_answer_service.is_satellite_question(payload.message):
        try:
            logged_in = bool(_get_current_user(authorization))
        except HTTPException:
            logged_in = False
        language = payload.language if payload.language in field_answer_service.TEXT else "en"
        return AssistantChatResponse(
            reply=field_answer_service.answer(
                language, [(p.lon, p.lat) for p in payload.boundary], payload.lat, payload.lon,
                payload.location, logged_in,
            ),
            language=language,
            provider="satellite-data",
            suggested_questions=suggested_questions(language),
        )
    return assistant_service.reply(payload)
