"""Cases farmers opened by phone or in the app. Only agriculture experts may see or answer them."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.data import case_store
from app.routers.auth import _get_current_user, is_expert
from app.services import call_safety, call_tools
from app.services.weather_service import weather_service


def _expert(user: dict = Depends(_get_current_user)) -> dict:
    if not is_expert(user):
        raise HTTPException(status_code=403, detail="Only an agriculture expert can open farmer cases.")
    return user


router = APIRouter(prefix="/api/cases", tags=["Expert cases"])
LANGUAGE = {"te": "Telugu", "hi": "Hindi", "en": "English"}


class ExpertAnswer(BaseModel):
    kind: Literal["reply", "question", "visit", "undecided"]
    text: str = Field(..., min_length=5, max_length=500)


@router.get("")
def list_cases(_user: dict = Depends(_expert)):
    return case_store.waiting_first()


@router.get("/{number}")
def open_case(number: str, _user: dict = Depends(_expert)):
    case = case_store.get(number)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found.")
    found = call_tools._crop_problem(case["crop"], case["symptoms"]).get("matches", [])
    weather = weather_service.get_alert(location=case["place"]) if case["place"] else None
    return {
        **case,
        "caller": "" if case["caller"].startswith(case_store.WEB) else case["caller"],
        "from_app": case["caller"].startswith(case_store.WEB),
        "possible_causes": [{"name": m["name"], "symptoms": m["symptoms"]} for m in found],  # the computer's guess, kept apart
        "weather": weather.model_dump() if weather and weather.available else None,
    }


@router.post("/{number}/answer")
def answer_case(number: str, answer: ExpertAnswer, user: dict = Depends(_expert)):
    """The farmer hears this text exactly as written, so it is checked before it is saved."""
    case = case_store.get(number)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found.")
    text = " ".join(answer.text.split())
    if call_safety.mentions_chemical_advice(text):
        raise HTTPException(status_code=422, detail="This names a pesticide, or a chemical or fertiliser amount. These are not read out by "
                            "phone because a misheard dose is dangerous. Ask the farmer to meet the agriculture officer instead.")
    if call_safety.problem_with(text, case["language"], call_safety.numbers_in([text])) == "language":
        raise HTTPException(status_code=422, detail=f"This farmer speaks {LANGUAGE[case['language']]}. Please write in {LANGUAGE[case['language']]}.")
    try:
        case_store.add_event(number, f"expert:{user['user_id']}", answer.kind, text)
    except case_store.CaseError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return open_case(number, user)
