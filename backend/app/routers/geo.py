from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.models.schemas import LatLonPoint
from app.routers.auth import _get_current_user
from app.services.geospatial_service import geospatial_service
from app.services.plot_service import PlotsUnavailable, plot_service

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


class PlotRequest(BaseModel):
    village: str = Field(min_length=1, max_length=80)
    mandal: str = Field(min_length=1, max_length=80)
    district: str = Field(min_length=1, max_length=80)
    survey_number: str = Field(min_length=1, max_length=30)
    # The map has the numbers from before the resurvey. A new (LPM) number can belong to someone else's old plot,
    # so it must never be looked up here.
    number_type: Literal["old"]


def _no_map(exc: PlotsUnavailable) -> HTTPException:
    return HTTPException(status_code=503, detail="Survey number search is not available right now. Please mark your field on the map.")


@router.get("/plot-villages")
def plot_villages(q: str = Query(min_length=2, max_length=80), _user: dict = Depends(_get_current_user)):
    try:
        return [dict(village=v, mandal=m, district=d) for v, m, d in plot_service.search_village(q)]
    except PlotsUnavailable as exc:
        raise _no_map(exc) from exc


@router.post("/plots")
def find_plots(payload: PlotRequest, _user: dict = Depends(_get_current_user)):
    """Plots with this old survey number. POST, so that the number is not written into web server logs."""
    where = (payload.district, payload.mandal, payload.village, payload.survey_number)
    try:
        found = plot_service.find(*where)
        nearest = [] if found["plots"] else plot_service.coverage(*where)["nearest"]
    except PlotsUnavailable as exc:
        raise _no_map(exc) from exc
    for p in found["plots"]:
        p["boundary"] = [dict(lat=round(lat, 6), lon=round(lon, 6)) for lon, lat in p["boundary"]]
    return {**found, "nearest": nearest}
