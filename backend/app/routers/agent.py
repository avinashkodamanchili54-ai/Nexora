"""Web agent endpoints. Every one needs a login, because each turn spends API credit.

A turn can end in three ways, and the response says which:
- `reply` alone - speak it.
- `reply` plus `action` - speak it, carry the action out in the browser, then post the outcome to
  /action-result so the agent can finish what it was saying.
- `reply` plus `confirm` - the agent is asking before changing anything. The next turn's text is
  read as the answer, and only a clear yes writes.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from app.data import field_store
from app.data.store import DatabaseUnavailable
from app.routers.auth import _get_current_user
from app.services import agent_tools, evidence_service, farm_context
from app.services.auth_service import decode_token
from app.services.web_agent_service import LANGUAGE_NAMES, web_agent_service

router = APIRouter(prefix="/api/agent", tags=["Agent"])

Language = Literal["te", "hi", "en", "ta", "kn"]


class StartRequest(BaseModel):
    language: Language = "te"


class TurnRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    language: str = Field(default="", max_length=5)   # the one spoken last, which may not be the page's


class ActionResultRequest(BaseModel):
    tool_call_id: str = Field(min_length=1, max_length=64)
    result: Dict = Field(default_factory=dict)


_AHEAD = ThreadPoolExecutor(2, thread_name_prefix="ahead")


def _farmer(authorization: Optional[str] = Header(None)) -> str:
    """Who is asking, from the signed login token alone. /start has already checked the account in the database, and a
    conversation opens only for the account that started it, so later turns need not wait for the database again."""
    token = decode_token(authorization[len("Bearer "):]) if (authorization or "").startswith("Bearer ") else None
    if not token or not token.get("user_id"):
        raise HTTPException(status_code=401, detail="Please log in again.")
    return token["user_id"]


def _profile(user: dict) -> str:
    """What the agent is told about this farmer, in one line, from their own saved fields.

    Only what is actually recorded. Nothing is filled in, so the agent cannot talk about a crop or
    a sowing date the farmer never gave.
    """
    parts = [f"Name: {user.get('name') or 'not given'}."]
    farm = user.get("farm_profile") or {}
    if user.get("crop_type"):
        parts[0] += f" Main crop: {user['crop_type']}."
    if farm.get("location") and farm["location"] != "India":
        parts[0] += f" Farm place: {farm['location']}."
    try:
        fields = field_store.list_fields(user.get("user_id", ""))
    except DatabaseUnavailable:
        return parts[0] + " Their saved fields cannot be read right now."
    if not fields:
        return parts[0] + " No fields saved yet."
    for f in fields[:5]:
        season = f.get("season") or {}
        detail = [f"field '{f['name']}'"]
        if f.get("district"):
            detail.append(f"in {f['district']}")
        if f.get("acreage"):
            detail.append(f"{f['acreage']} acres")
        if season.get("crop"):
            detail.append(f"growing {season['crop']}")
        if f.get("days_after_sowing") is not None:
            detail.append(f"sown {f['days_after_sowing']} days ago ({f.get('growth_stage')})")
        parts.append(" ".join(detail) + f" [field_id {f['field_id']}].")
    return " ".join(parts)


def _session_or_404(session_id: str, user_id: str):
    session = web_agent_service.get(session_id, user_id)
    if session is None:
        raise HTTPException(status_code=404, detail="That conversation has ended. Start a new one.")
    return session


def _response(session, result: dict) -> dict:
    web_agent_service.keep()
    return {
        "session_id": session.session_id,
        "reply": result.get("reply", ""),
        "outcome": result.get("outcome", ""),
        "language": result.get("language", session.language),
        "action": result.get("action"),
        "confirm": result.get("confirm") or "",
        # False when no check exists for this language's script, so the page can say the reply was
        # not checked for language rather than implying it was.
        "language_checked": web_agent_service.language_checked(session),
    }


@router.post("/start")
def start(payload: StartRequest, user: dict = Depends(_get_current_user)) -> dict:
    session = web_agent_service.start(user, payload.language, _profile(user))
    if session.farm.get("location"):   # fetched now, so it is ready when the farmer asks or a photo comes back
        _AHEAD.submit(evidence_service.weather, session.farm["location"], session.farm.get("center_lat"), session.farm.get("center_lon"))
    _AHEAD.submit(farm_context.about, user["user_id"])
    farmer = agent_tools.Context(user_id=user["user_id"])
    _AHEAD.submit(lambda: asyncio.run(agent_tools.get("get_weather", "web").handler(farmer, {})))
    return {
        "session_id": session.session_id,
        "language": session.language,
        "language_name": LANGUAGE_NAMES[session.language],
        "language_checked": web_agent_service.language_checked(session),
    }


@router.post("/{session_id}/turn")
async def turn(session_id: str, payload: TurnRequest,
               user_id: str = Depends(_farmer)) -> dict:
    session = _session_or_404(session_id, user_id)
    if payload.language in LANGUAGE_NAMES:
        session.language = payload.language
    return _response(session, await web_agent_service.turn(session, payload.text))


@router.post("/{session_id}/action-result")
async def action_result(session_id: str, payload: ActionResultRequest,
                        user_id: str = Depends(_farmer)) -> dict:
    session = _session_or_404(session_id, user_id)
    result = await web_agent_service.resume_action(session, payload.tool_call_id, payload.result)
    return _response(session, result)


@router.post("/{session_id}/end")
def end(session_id: str, user_id: str = Depends(_farmer)) -> dict:
    return {"ended": web_agent_service.end(session_id, user_id)}
