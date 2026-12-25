"""Call agent endpoints. Every one needs a login, because each turn spends API credit."""

from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.routers.auth import _get_current_user
from app.services.auth_service import decode_token
from app.services.call_agent_service import CallError, call_agent_service
from app.services.sarvam_service import sarvam_service

router = APIRouter(prefix="/api/call", tags=["Call Agent"])

MAX_AUDIO_BYTES = 2 * 1024 * 1024  # Sarvam accepts up to 30 seconds; the page stops at 25
AUDIO_TYPES = {"audio/webm", "audio/ogg", "audio/mp4", "audio/wav", "audio/mpeg"}


class StartRequest(BaseModel):
    language: Literal["te", "hi", "en"] = "te"


class TurnRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class KeyRequest(BaseModel):
    key: Literal["*", "#", "0"]


def _caller_id(authorization: Optional[str] = Header(None)) -> str:
    """Checks the token only. The account itself was checked when the call started."""
    token = (authorization or "").removeprefix("Bearer ")
    user_id = (decode_token(token) or {}).get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Please log in again.")
    return user_id


def _http(exc: CallError) -> HTTPException:
    return HTTPException(status_code=exc.status, detail=str(exc))


@router.post("/start")
async def start_call(payload: StartRequest, user: dict = Depends(_get_current_user)):
    if not sarvam_service.is_configured():
        raise HTTPException(status_code=503, detail="The call agent is not set up yet. SARVAM_API_KEY is missing.")
    farm = user.get("farm_profile") or {}
    try:
        return call_agent_service.start(
            user["user_id"], payload.language, str(user.get("crop_type") or ""), str(farm.get("location") or "")
        )
    except CallError as exc:
        raise _http(exc) from exc


@router.post("/{session_id}/turn")
async def text_turn(session_id: str, payload: TurnRequest, user_id: str = Depends(_caller_id)):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Please type a question.")
    try:
        return await call_agent_service.text_turn(session_id, user_id, text)
    except CallError as exc:
        raise _http(exc) from exc


@router.post("/{session_id}/voice")
async def voice_turn(session_id: str, audio: UploadFile = File(...), user_id: str = Depends(_caller_id)):
    content_type = (audio.content_type or "").split(";")[0].strip().lower()
    if content_type not in AUDIO_TYPES:
        raise HTTPException(status_code=422, detail="This audio format is not supported.")
    data = await audio.read(MAX_AUDIO_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The recording is empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="The recording is too long.")
    try:
        return await call_agent_service.voice_turn(session_id, user_id, data, content_type)
    except CallError as exc:
        raise _http(exc) from exc


@router.post("/{session_id}/key")
async def press_key(session_id: str, payload: KeyRequest, user_id: str = Depends(_caller_id)):
    try:
        return call_agent_service.key(session_id, user_id, payload.key)
    except CallError as exc:
        raise _http(exc) from exc


@router.post("/{session_id}/end")
async def end_call(session_id: str, user_id: str = Depends(_caller_id)):
    try:
        call_agent_service.end(session_id, user_id)
    except CallError as exc:
        raise _http(exc) from exc
    return {"ended": True}
