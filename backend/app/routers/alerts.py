"""
Alerts router: GET /api/alerts
Ranked weather alerts for the farmer.
"""
from fastapi import APIRouter
from typing import Optional
from datetime import datetime, timezone

from app.models.schemas import WeatherAlert
from app.services.weather_service import weather_service

router = APIRouter(prefix="/api/alerts", tags=["alerts"])

SEVERITY_ORDER = {"critical": 0, "high": 1, "moderate": 2, "info": 3}


def _weather_alerts(weather: Optional[WeatherAlert]) -> list:
    """Alerts from measured weather only. No weather, or a missing number, means no alert."""
    alerts = []
    if not weather or not weather.available:
        return alerts

    days = weather.spray_windows[:2]  # today and tomorrow
    rain = max((d.rain_mm or 0 for d in days), default=0)
    wind = max((d.wind_kmh or 0 for d in days), default=0)
    hum = weather.humidity_percent or 0
    temp = max([weather.temperature_c or 0, *(d.max_temp_c or 0 for d in days)])

    if rain > 50:
        alerts.append({
            "id": "weather-heavy-rain",
            "type": "weather",
            "severity": "critical",
            "icon": "🌧️",
            "title": "Heavy Rainfall Alert",
            "body": f"Rainfall of {rain:.0f} mm expected. Check that field drains are open.",
            "action": "Open Risk Radar",
            "action_tab": "radar",
        })
    elif rain > 20:
        alerts.append({
            "id": "weather-moderate-rain",
            "type": "weather",
            "severity": "moderate",
            "icon": "🌦️",
            "title": "Moderate Rain Expected",
            "body": f"{rain:.0f} mm rain expected. Avoid fungicide/pesticide spraying for next 24 h.",
            "action_tab": "radar",
        })

    if hum > 85:
        alerts.append({
            "id": "weather-high-humidity",
            "type": "disease_risk",
            "severity": "high",
            "icon": "💧",
            "title": "High Humidity",
            "body": f"Humidity at {hum:.0f}%. Leaves may stay wet for long. Check the crop for new spots.",
            "action": "Scan Crop",
            "action_tab": "scanner",
        })

    if temp > 38:
        alerts.append({
            "id": "weather-heat-stress",
            "type": "weather",
            "severity": "moderate",
            "icon": "🌡️",
            "title": "Heat Stress Warning",
            "body": f"Temperature {temp:.0f}°C. Irrigate early morning or evening to reduce crop stress.",
            "action_tab": "radar",
        })

    if wind > 50:
        alerts.append({
            "id": "weather-high-wind",
            "type": "weather",
            "severity": "high",
            "icon": "💨",
            "title": "Strong Winds",
            "body": f"Wind speed {wind:.0f} km/h. Delay all spray operations. Secure nursery/greenhouse structures.",
        })

    return alerts


@router.get("")
def get_alerts(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    crop: str = "Paddy (Rice)",
    growth_stage: str = "Vegetative",
    location: Optional[str] = None,
):
    """Return ranked alerts list for a farmer's field context."""
    weather = None
    if location or (lat is not None and lon is not None):
        weather = weather_service.get_alert(location=location, lat=lat, lon=lon, crop=crop, growth_stage=growth_stage)
    # No fertiliser or spraying advice here: it needs a source and the field's own condition.
    alerts = _weather_alerts(weather)

    # Sort by severity
    alerts.sort(key=lambda a: SEVERITY_ORDER.get(a.get("severity", "info"), 99))

    # Add timestamps + unique IDs
    now = datetime.now(timezone.utc).isoformat()
    for a in alerts:
        a.setdefault("timestamp", now)
        a.setdefault("read", False)

    return {"alerts": alerts, "count": len(alerts)}

