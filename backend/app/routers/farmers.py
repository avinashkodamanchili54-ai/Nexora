from datetime import date, datetime
import json
import uuid
from typing import List
from fastapi import APIRouter, Depends, HTTPException

from app.config import DATA_DIR
from app.models.schemas import FarmerProfile, FarmerRegisterRequest
from app.routers.auth import _get_current_user
from app.services import growth_stage

router = APIRouter(prefix="/api/farmers", tags=["Farmers"])
FARMERS_FILE = DATA_DIR / "farmers.json"


UNKNOWN_STAGE = growth_stage.UNKNOWN_STAGE
_compute_growth_stage = growth_stage.compute


def _load_farmers() -> dict:
    if not FARMERS_FILE.exists():
        return {}
    return json.loads(FARMERS_FILE.read_text(encoding="utf-8"))


def _save_farmers(data: dict) -> None:
    FARMERS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


@router.post("/register", response_model=FarmerProfile)
def register_farmer(payload: FarmerRegisterRequest, user: dict = Depends(_get_current_user)):
    farmers = _load_farmers()
    farmer_id = str(uuid.uuid4())[:8]
    days, stage = _compute_growth_stage(payload.sowing_date)
    profile = FarmerProfile(
        farmer_id=farmer_id,
        days_after_sowing=days,
        growth_stage=stage,
        **payload.model_dump(),
    )
    farmers[farmer_id] = {**profile.model_dump(), "user_id": user["user_id"]}
    _save_farmers(farmers)
    return profile


def _profile(record: dict) -> FarmerProfile:
    """Old records have no stage, and a saved stage is out of date the next day, so it is worked out again."""
    days, stage = _compute_growth_stage(record.get("sowing_date"))
    return FarmerProfile(**{**record, "days_after_sowing": days, "growth_stage": stage})


@router.get("", response_model=List[FarmerProfile])
def list_farmers(user: dict = Depends(_get_current_user)):
    """Only the farm records this login saved."""
    return [_profile(item) for item in _load_farmers().values() if item.get("user_id") == user["user_id"]]


@router.get("/{farmer_id}", response_model=FarmerProfile)
def get_farmer(farmer_id: str, user: dict = Depends(_get_current_user)):
    record = _load_farmers().get(farmer_id)
    if not record or record.get("user_id") != user["user_id"]:
        raise HTTPException(status_code=404, detail="Farmer not found.")
    return _profile(record)
