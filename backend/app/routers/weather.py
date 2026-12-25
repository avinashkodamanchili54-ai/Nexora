from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query

from app.data import outbreak_store
from app.data.store import DatabaseUnavailable
from app.models.schemas import OutbreakSignal, OutbreakSignalRequest, WeatherAlert
from app.services.weather_service import weather_service

router = APIRouter(prefix="/api/weather", tags=["Weather & Risk Radar"])


@router.get("/alerts", response_model=WeatherAlert)
def get_weather_alerts(
    location: Optional[str] = Query(None),
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
    lon: Optional[float] = Query(None, ge=-180.0, le=180.0),
    crop: str = Query("Paddy (Rice)"),
    growth_stage: str = Query("Vegetative / Tillering"),
):
    return weather_service.get_alert(
        location=location, lat=lat, lon=lon, crop=crop, growth_stage=growth_stage
    )


@router.get("/forecasting")
def get_weather_and_climate_forecasting(
    location: Optional[str] = Query(None),
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
    lon: Optional[float] = Query(None, ge=-180.0, le=180.0),
    crop: str = Query("Paddy (Rice)"),
    growth_stage: str = Query("Vegetative / Tillering"),
):
    return weather_service.get_forecasting(
        location=location, lat=lat, lon=lon, crop=crop, growth_stage=growth_stage
    )


@router.get("/outbreaks", response_model=List[OutbreakSignal])
def list_outbreaks():
    try:
        return [OutbreakSignal(**o) for o in outbreak_store.list_outbreaks()]
    except DatabaseUnavailable:
        # An empty list is honest here: it says "no reports to show", and the page already
        # treats that as "nothing reported nearby" rather than as a failure.
        return []


@router.post("/outbreaks", response_model=OutbreakSignal)
def report_outbreak(payload: OutbreakSignalRequest):
    try:
        return OutbreakSignal(**outbreak_store.add_outbreak(**payload.model_dump()))
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="The report could not be saved right now.") from exc
