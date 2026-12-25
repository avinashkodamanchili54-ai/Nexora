"""After a scan: three questions the farmer answers, then what they may actually spray.

This is the route that replaces "ask someone else" with an answer. It is deliberately a second
call, made after the diagnosis is on screen, so that looking up the register never delays the
result and never changes it.
"""
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.config import DATA_DIR
from app.routers.auth import _get_current_user
from app.services import field_questions, kvk_service, register_service
from app.services.india_places import state_of
from app.services.knowledge_store import connect
from app.services.recommendation_service import recommendation_service

router = APIRouter(prefix="/api/predict", tags=["field-check"])
MAX_CANDIDATES = 3


class Candidate(BaseModel):
    disease_id: str
    disease_name: str = ""
    confidence: float = 0.0


class FieldCheckRequest(BaseModel):
    disease_id: str
    crop_name: str = ""
    language: str = "en"
    place: str = ""          # the farmer's district or town, when the app knows it
    pin: str = ""
    top_candidates: List[Candidate] = Field(default_factory=list)
    answers: Dict[str, str] = Field(default_factory=dict)


def _db():
    path = DATA_DIR / "knowledge.db"
    if not path.exists():
        raise HTTPException(status_code=503, detail="The advice database is not available on this server.")
    return connect(path)


def _organic_first(disease_id: str) -> List[str]:
    """Non-chemical steps come first: they cost less and carry no waiting period."""
    guidance = recommendation_service.get_guidance(disease_id)
    return list(getattr(guidance, "organic_controls", []) or []) if guidance else []


@router.post("/field-check")
def field_check(payload: FieldCheckRequest, _user: dict = Depends(_get_current_user)):
    candidates = [c.model_dump() for c in payload.top_candidates[:MAX_CANDIDATES]] or [
        {"disease_id": payload.disease_id, "disease_name": payload.disease_id, "confidence": 0.0}]

    questions = field_questions.questions_for(payload.disease_id, payload.language)
    answered = {k: v for k, v in payload.answers.items() if v}
    result = field_questions.weigh(candidates, answered)

    conn = _db()
    try:
        advice = register_service.advice_for(conn, payload.disease_id, payload.crop_name)
    finally:
        conn.close()

    # A farmer who has not answered the questions, or whose answers contradict the photo, is not
    # given a spray to buy. Spraying the wrong thing is the mistake this whole feature exists to stop.
    withhold = result["verdict"] == "disagrees" or (questions and not answered)
    sprays = [] if withhold else [s._asdict() for s in advice["sprays"]]

    if result["verdict"] == "disagrees":
        other = (result.get("farmer_points_to") or {}).get("disease_name") or "another problem"
        headline = (f"The photo says {candidates[0].get('disease_name')}, but what you describe fits {other}. "
                    f"Do not spray yet. Please show the crop to your Krishi Vigyan Kendra.")
    elif result["verdict"] == "agrees":
        headline = f"What you see matches the photo. This is most likely {candidates[0].get('disease_name')}."
    elif questions and not answered:
        headline = "Answer these three checks and the registered medicine for your crop will be shown."
    else:
        headline = (f"Your answers do not settle it. The photo result stays "
                    f"{candidates[0].get('disease_name')}, so treat it as likely but not certain.")

    # Naming the KVK is the whole point of "ask an expert". A farmer told to ask someone,
    # without being told who, asks the input shop instead - which is where blind spraying starts.
    profile = _user.get("farm_profile") or {}
    place = payload.place or profile.get("district") or profile.get("location") or ""
    state = state_of(place or profile.get("location"), profile.get("lat"), profile.get("lon"))
    kvk = kvk_service.advice_for(place, state, payload.pin or profile.get("pin") or "")

    # The second and third possibilities are always shown. A farmer who knows the model was unsure
    # asks a better question at the KVK than one who was given a single confident label.
    others = [
        {**c, "why_shown": "The photo model's next most likely answer. Mention it when you ask an expert."}
        for c in candidates[1:]
    ]

    return {
        "headline": headline,
        "verdict": result["verdict"],
        "questions": questions,
        "support": result.get("support", {}),
        "do_first": _organic_first(payload.disease_id),
        "spray": {"kind": advice["kind"], "note": advice["note"], "options": sprays,
                  "withheld": withhold and bool(advice["sprays"])},
        "other_possibilities": others,
        "kvk": kvk,
        "ask_expert": result["verdict"] == "disagrees" or advice["kind"] in ("not_in_register", "no_cure") or bool(others),
    }
