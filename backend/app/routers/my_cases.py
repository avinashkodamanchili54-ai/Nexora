"""A farmer's own cases, sent to an agriculture expert from the app. The phone does the same in case_flow.py."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.data import case_store
from app.routers.auth import _get_current_user
from app.services import call_safety
from app.services.call_agent_service import TEXT

router = APIRouter(prefix="/api/my-cases", tags=["My cases"])


class _Clean(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def tidy(cls, value):
        return " ".join(value.split()) if isinstance(value, str) else value


class NewCase(_Clean):
    language: Literal["te", "hi", "en"]  # the languages the expert's reply can be checked in
    crop: str = Field(min_length=2, max_length=60)
    crop_age: str = Field(min_length=1, max_length=60)
    symptoms: str = Field(min_length=10, max_length=500)
    place: str = Field("", max_length=100)
    urgent: bool = False
    agreed: Literal[True]  # nothing is saved or shared without this


class Update(_Clean):
    kind: Literal["better", "same", "worse", "farmer_answer"]
    text: str = Field("", max_length=500)


def _own(number: str, user: dict) -> dict:
    case = case_store.get(number)
    if not case or case["caller"] != case_store.WEB + user["user_id"]:
        raise HTTPException(status_code=404, detail="Case not found.")
    return {**{k: v for k, v in case.items() if k != "caller"},
            "events": [{**e, "actor": e["actor"].split(":")[0]} for e in case["events"]]}  # not which expert


def _stop_if_emergency(text: str, language: str) -> None:
    found = call_safety.emergency(text)
    if found:  # an expert may take a day to reply, so give the helpline now
        raise HTTPException(status_code=409, detail=TEXT[found][language])


@router.get("")
def my_cases(user: dict = Depends(_get_current_user)):
    return case_store.sent_by(user["user_id"])


@router.post("", status_code=201)
def send_case(new: NewCase, user: dict = Depends(_get_current_user)):
    _stop_if_emergency(new.symptoms, new.language)
    try:
        number = case_store.create(user_id=user["user_id"], **new.model_dump(exclude={"agreed"}))
    except case_store.CaseError as exc:
        raise HTTPException(status_code=429, detail=f"{exc} Please try again tomorrow, or call the Kisan Call Centre on "
                            f"{call_safety.KISAN_CALL_CENTRE}.") from exc
    return _own(number, user)


@router.get("/{number}")
def my_case(number: str, user: dict = Depends(_get_current_user)):
    return _own(number, user)


@router.post("/{number}/update")
def update_case(number: str, update: Update, user: dict = Depends(_get_current_user)):
    case = _own(number, user)
    answering = update.kind == "farmer_answer"
    if answering != (case["status"] == "needs_info") or case["status"] == "open":
        raise HTTPException(status_code=409, detail="Please wait for the expert's reply." if case["status"] == "open"
                            else "The expert asked a question. Please answer it first." if not answering
                            else "The expert has not asked a question.")
    if answering and len(update.text) < 2:
        raise HTTPException(status_code=422, detail="Please write your answer.")
    _stop_if_emergency(update.text, case["language"])
    case_store.add_event(number, "farmer", update.kind, update.text)
    return _own(number, user)
