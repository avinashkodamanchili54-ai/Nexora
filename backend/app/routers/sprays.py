"""The spray diary of a farmer, and the page of a crop buyer. A buyer sees only farmers who agreed, and never a phone number."""
from datetime import date
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.data import spray_store
from app.data.store import DatabaseUnavailable
from app.routers.auth import _get_current_user, is_buyer
from app.services import spray_diary

router = APIRouter(prefix="/api", tags=["Spray diary"])
_DOWN = HTTPException(status_code=503, detail="The records cannot be reached right now.")


class NewSpray(BaseModel):
    crop: str = Field(min_length=2, max_length=60)
    product: str = Field(min_length=2, max_length=80)
    sprayed_on: date
    acres: Optional[float] = Field(None, gt=0, le=1000)
    language: str = Field("en", max_length=5)


class Join(BaseModel):
    code: str = Field(pattern=r"^\d{6}$")
    agreed: Literal[True]   # nothing is shared without this


class BuyerDetails(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    avoid: List[str] = Field(default_factory=list, max_length=60)


def _buyer(user: dict = Depends(_get_current_user)) -> dict:
    if not is_buyer(user):
        raise HTTPException(status_code=403, detail="This page is for crop buyers.")
    return user


@router.get("/sprays")
def my_diary(user: dict = Depends(_get_current_user)):
    try:
        buyers = spray_store.shared_with(user["user_id"])
        rows = spray_store.of_farmer(user["user_id"])
    except DatabaseUnavailable as exc:
        raise _DOWN from exc
    return {"sprays": [spray_diary.with_verdict(r, buyers) for r in rows], "buyers": [{"buyer_id": b["buyer_id"], "name": b["name"]} for b in buyers]}


@router.post("/sprays", status_code=201)
def add(new: NewSpray, user: dict = Depends(_get_current_user)):
    try:
        done = spray_diary.record(user["user_id"], {**new.model_dump(), "sprayed_on": new.sprayed_on.isoformat()}, new.language, "web")
    except DatabaseUnavailable as exc:
        raise _DOWN from exc
    if done.get("error"):
        raise HTTPException(status_code=422, detail=done["error"])
    return done


@router.delete("/sprays/{spray_id}", status_code=204)
def remove(spray_id: str, user: dict = Depends(_get_current_user)):
    try:
        if not spray_store.remove(user["user_id"], spray_id):
            raise HTTPException(status_code=404, detail="Entry not found.")
    except DatabaseUnavailable as exc:
        raise _DOWN from exc


@router.post("/sprays/buyers", status_code=201)
def join(req: Join, user: dict = Depends(_get_current_user)):
    try:
        buyer = spray_store.buyer_by_code(req.code)
        if not buyer:
            raise HTTPException(status_code=404, detail="No buyer has this code.")
        spray_store.share(user["user_id"], buyer["buyer_id"])
    except DatabaseUnavailable as exc:
        raise _DOWN from exc
    return buyer


@router.delete("/sprays/buyers/{buyer_id}", status_code=204)
def stop(buyer_id: str, user: dict = Depends(_get_current_user)):
    try:
        spray_store.stop_sharing(user["user_id"], buyer_id)
    except DatabaseUnavailable as exc:
        raise _DOWN from exc


@router.get("/buyer")
def my_farmers(user: dict = Depends(_buyer)):
    try:
        buyer = spray_store.buyer_of(user["user_id"])
        return {"buyer": buyer, "farmers": spray_diary.for_buyer(buyer) if buyer else []}
    except DatabaseUnavailable as exc:
        raise _DOWN from exc


@router.put("/buyer")
def save_buyer(new: BuyerDetails, user: dict = Depends(_buyer)):
    avoid = sorted({" ".join(a.split())[:60] for a in new.avoid if a.strip()})
    try:
        return spray_store.save_buyer(user["user_id"], " ".join(new.name.split()), avoid)
    except DatabaseUnavailable as exc:
        raise _DOWN from exc
