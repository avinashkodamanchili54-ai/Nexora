from typing import List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.models.schemas import LatLonPoint
from app.routers.auth import _get_current_user
from app.services.geospatial_service import geospatial_service

router = APIRouter(prefix="/api/geo", tags=["geo"])


class FieldHealthRequest(BaseModel):
    """Either a field outline (3 or more corners) or a single point."""

    lat: Optional[float] = Field(None, ge=-90, le=90)
    lon: Optional[float] = Field(None, ge=-180, le=180)
    boundary: List[LatLonPoint] = Field(default_factory=list, max_length=500)


@router.post("/field-health")
def field_health(payload: FieldHealthRequest, _user: dict = Depends(_get_current_user)):
    """Greenness and moisture history of the area sent in the request. Nothing is stored about the user."""
    ring = [(p.lon, p.lat) for p in payload.boundary]
    return geospatial_service.field_health(payload.lat, payload.lon, ring or None)
