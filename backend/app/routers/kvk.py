"""Where to find a real person: the farmer's own Krishi Vigyan Kendra."""
from fastapi import APIRouter, Depends

from app.routers.auth import _get_current_user
from app.services import kvk_service
from app.services.india_places import state_of

router = APIRouter(prefix="/api/kvk", tags=["kvk"])


@router.get("/near")
def near(place: str = "", state: str = "", pin: str = "", user: dict = Depends(_get_current_user)):
    """KVKs for a place. Falls back to whatever the farmer's saved profile knows."""
    profile = user.get("farm_profile") or {}
    place = place or profile.get("district") or profile.get("location") or ""
    state = state or state_of(place or profile.get("location"), profile.get("lat"), profile.get("lon"))
    return kvk_service.advice_for(place, state, pin or profile.get("pin") or "")
