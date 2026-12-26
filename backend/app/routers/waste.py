"""Crop waste for sale. Farmers list it free; a buyer sees a name and phone number only after the farmer accepts the price."""
from datetime import date
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.data import spray_store, waste_store
from app.data.store import DatabaseUnavailable
from app.routers.auth import _get_current_user
from app.routers.sprays import _DOWN, _buyer
from app.services import waste_market

router = APIRouter(prefix="/api", tags=["Crop waste"])


class NewLot(BaseModel):
    crop: str = Field(min_length=2, max_length=60)
    kind: Literal["straw", "stalks", "husk", "cobs", "leaves", "other"]
    acres: Optional[float] = Field(None, gt=0, le=1000)
    tonnes: Optional[float] = Field(None, gt=0, le=5000)
    place: str = Field(min_length=2, max_length=80)
    ready_on: Optional[date] = None
    language: str = Field("en", max_length=5)


class Accept(BaseModel):
    offer_id: str = Field(max_length=40)
    price: float
    agreed: Literal[True]   # the buyer gets the farmer's name and phone number


class Offer(BaseModel):
    price: float = Field(ge=waste_market.MIN_PRICE, le=waste_market.MAX_PRICE)


class Weight(BaseModel):
    tonnes: float = Field(gt=0, le=5000)


def _do(work, *args):
    try:
        return work(*args)
    except DatabaseUnavailable as exc:
        raise _DOWN from exc


def _must(done: bool) -> dict:
    if not done:
        raise HTTPException(status_code=409, detail="This has changed. Open the page again.")
    return {"ok": True}


def _my_buyer(user: dict = Depends(_buyer)) -> str:
    found = _do(spray_store.buyer_of, user["user_id"])
    if not found:
        raise HTTPException(status_code=409, detail="Save your company name first.")
    return found["buyer_id"]


@router.get("/waste")
def my_lots(user: dict = Depends(_get_current_user)):
    return _do(waste_store.of_farmer, user["user_id"])


@router.post("/waste", status_code=201)
def add(new: NewLot, user: dict = Depends(_get_current_user)):
    done = _do(waste_market.list_lot, user["user_id"], new.model_dump(mode="json"), new.language)
    if done.get("error"):
        raise HTTPException(status_code=422, detail=done["error"])
    return done


@router.delete("/waste/{lot_id}")
def cancel(lot_id: str, user: dict = Depends(_get_current_user)):
    return _must(_do(waste_store.cancel, user["user_id"], lot_id))


@router.post("/waste/accept")
def accept(req: Accept, user: dict = Depends(_get_current_user)):
    return _must(_do(waste_store.accept, user["user_id"], req.offer_id, req.price))


@router.post("/waste/{lot_id}/paid")
def paid(lot_id: str, user: dict = Depends(_get_current_user)):
    return _must(_do(waste_store.paid, user["user_id"], lot_id))


@router.get("/buyer/waste")
def market(buyer_id: str = Depends(_my_buyer)):
    return {"lots": _do(waste_store.open_lots, buyer_id), "deals": _do(waste_store.deals, buyer_id), "commission": waste_market.COMMISSION}


@router.post("/buyer/waste/{lot_id}/offer")
def make_offer(lot_id: str, new: Offer, buyer_id: str = Depends(_my_buyer)):
    return _must(_do(waste_store.offer, buyer_id, lot_id, round(new.price)))


@router.post("/buyer/waste/{lot_id}/collected")
def weigh(lot_id: str, new: Weight, buyer_id: str = Depends(_my_buyer)):
    return _must(_do(waste_store.collected, buyer_id, lot_id, round(new.tonnes, 3), waste_market.COMMISSION))
