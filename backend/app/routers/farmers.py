"""Farm records. Each one is a field in public.fields with its current season.

This used to be local_data/farmers.json, which also kept the farmer's name, phone and language -
all three already stored on the account. Two copies of a phone number cannot both be right, so the
identity fields in the response now come from the signed-in account and only the field itself is
stored here. That is also why a farmer can now have more than one.
"""

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from app.data import field_store
from app.data.store import DatabaseUnavailable
from app.models.schemas import FarmerProfile, FarmerRegisterRequest, LatLonPoint
from app.routers.auth import _get_current_user
from app.services import growth_stage

router = APIRouter(prefix="/api/farmers", tags=["Farmers"])

UNKNOWN_STAGE = growth_stage.UNKNOWN_STAGE
_compute_growth_stage = growth_stage.compute


def _unavailable(exc: DatabaseUnavailable) -> HTTPException:
    return HTTPException(status_code=503, detail="Farm records are not available right now.")


def _profile(field: dict, user: dict) -> FarmerProfile:
    """Builds the response from the field plus the account it belongs to.

    The growth stage is worked out from the sowing date on every read, never stored: a stage saved
    yesterday is wrong today.
    """
    season = field.get("season") or {}
    sowing = str(season["sowing_date"]) if season.get("sowing_date") else ""
    days, stage = _compute_growth_stage(sowing or None)
    return FarmerProfile(
        farmer_id=field["field_id"],
        name=user.get("name") or "",
        phone=user.get("phone") or "",
        preferred_language=user.get("preferred_language") or "te",
        # The district only. The field's name is a label the farmer chose, not a place, and
        # falling back to it would hand a location to a farmer who never gave one.
        location=field.get("district") or "",
        crop=season.get("crop") or "Paddy (Rice)",
        variety=season.get("variety") or "",
        acreage=field.get("acreage") or 2.5,
        sowing_date=sowing,
        center_lat=field.get("center_lat"),
        center_lon=field.get("center_lon"),
        boundary_coords=[LatLonPoint(lat=lat, lon=lon) for lon, lat in (field.get("boundary") or [])],
        daily_check=bool(field.get("consent_monitoring")),
        days_after_sowing=days,
        growth_stage=stage,
        village=str((field.get("land") or {}).get("village") or field.get("name") or ""),
        survey_number=str((field.get("land") or {}).get("survey_no") or ""),
        saved_acres=field.get("acreage"),
    )


@router.post("/register", response_model=FarmerProfile)
def register_farmer(payload: FarmerRegisterRequest, user: dict = Depends(_get_current_user)):
    """Saves one field for the signed-in farmer. Called again, it saves another field, not a copy."""
    try:
        field = field_store.save_field(
            user_id=user["user_id"],
            name=payload.location or "My field",
            center_lat=payload.center_lat,
            center_lon=payload.center_lon,
            # geospatial_service reads [lon, lat]; the API sends {lat, lon}.
            boundary=[[p.lon, p.lat] for p in payload.boundary_coords],
            district=payload.location,
            acreage=payload.acreage,
            crop=payload.crop,
            variety=payload.variety,
            sowing_date=payload.sowing_date or None,
            consent_monitoring=payload.daily_check,
        )
    except DatabaseUnavailable as exc:
        raise _unavailable(exc) from exc
    return _profile(field, user)


@router.get("", response_model=List[FarmerProfile])
def list_farmers(user: dict = Depends(_get_current_user)):
    """Only the fields this login saved. Ownership is filtered in the SQL, not here."""
    try:
        return [_profile(f, user) for f in field_store.list_fields(user["user_id"])]
    except DatabaseUnavailable as exc:
        raise _unavailable(exc) from exc


@router.get("/{farmer_id}", response_model=FarmerProfile)
def get_farmer(farmer_id: str, user: dict = Depends(_get_current_user)):
    try:
        field = field_store.get_field(farmer_id, user["user_id"])
    except DatabaseUnavailable as exc:
        raise _unavailable(exc) from exc
    if not field:
        raise HTTPException(status_code=404, detail="Farmer not found.")
    return _profile(field, user)
