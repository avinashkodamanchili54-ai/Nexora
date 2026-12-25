"""
Alerts router.
GET /api/alerts            weather alerts for one place
POST /api/alerts/read      remembers which alerts this farmer has read
GET, POST /api/alerts/calls   whether this farmer wants a phone call for new alerts
GET /api/alerts/my-farms   weather, satellite and leaf photo alerts of this login, kept in the database until they are read

Each alert has a code and its measured values, so the page can say it in the farmer's language.
"""
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.data import alert_call_store, alert_store, field_store, scan_store
from app.data.store import DatabaseUnavailable
from app.models.schemas import WeatherAlert
from app.routers.auth import _get_current_user
from app.services import alert_calls, farm_context, farm_weather, field_monitor, medicine_answer, photo_result, translation_service
from app.services.knowledge_terms import crop_keys
from app.services.weather_service import INDIA, weather_service

log = logging.getLogger("alerts")
router = APIRouter(prefix="/api/alerts", tags=["alerts"])

MAX_FARMS = 10  # newest first
PHOTO_DAYS = 7  # an older photo does not describe the crop now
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
            "code": "heavy_rain",
            "values": {"rain": round(rain)},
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
            "code": "moderate_rain",
            "values": {"rain": round(rain)},
            "type": "weather",
            "severity": "moderate",
            "icon": "🌦️",
            "title": "Moderate Rain Expected",
            "body": f"{rain:.0f} mm rain expected. Avoid fungicide/pesticide spraying for next 24 h.",
            "action_tab": "radar",
        })

    # Later days in the same forecast, so there is time to get ready.
    later = next((d for d in weather.spray_windows[2:] if (d.rain_mm or 0) > 20), None)
    if later:
        alerts.append({
            "id": f"weather-rain-ahead-{later.date}",
            "code": "rain_ahead",
            "values": {"rain": round(later.rain_mm), "date": later.date},
            "type": "weather",
            "severity": "moderate",
            "icon": "📅",
            "title": "Rain Coming",
            "body": f"The forecast shows about {later.rain_mm:.0f} mm of rain on {later.date}. Plan harvest and spraying around it.",
            "action_tab": "radar",
        })

    if hum > 85:
        alerts.append({
            "id": "weather-high-humidity",
            "code": "high_humidity",
            "values": {"humidity": round(hum)},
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
            "code": "heat_stress",
            "values": {"temp": round(temp)},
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
            "code": "high_wind",
            "values": {"wind": round(wind)},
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


def _satellite_alert(field: Dict) -> Optional[Dict]:
    """Only from the saved check, and only when a recent image shows a real fall. It names no disease."""
    result = field_monitor.saved_result(field)
    if not result or not result.get("available") or not result.get("recent") or result.get("trend") != "falling":
        return None
    day = result["latest"]["date"]
    return {
        "id": f"greenness-{day}", "code": "greenness_falling", "values": {"date": day}, "type": "satellite",
        "severity": "high", "icon": "🛰️", "title": "Greenness is falling",
        "body": f"The satellite image of {day} is less green than 3 to 8 weeks earlier. "
                "This is normal when a crop ripens. If yours is still growing, go and check the field.",
        "action": "Scan Crop", "action_tab": "scanner",
    }


def _photo_alert(user_id: str) -> Optional[Dict]:
    """The newest leaf photo result, only when it is recent, sure and not healthy. Nothing is predicted from weather."""
    try:
        scan = scan_store.latest_scan(user_id)
    except DatabaseUnavailable:
        return None
    if not scan or photo_result.is_healthy(scan) or not photo_result.is_sure(scan):
        return None
    until = scan["created_at"] + timedelta(days=PHOTO_DAYS)
    if until < datetime.now(timezone.utc):
        return None
    name, day = scan["disease_name"].split(" — ")[-1], scan["created_at"].astimezone(INDIA).date().isoformat()
    return {
        "id": f"photo-{scan['scan_id']}", "code": "photo_result", "values": {"disease": name, "date": day}, "type": "photo",
        "severity": "high", "icon": "📸", "title": "Your leaf photo needs attention",
        "body": f"The photo of {day} looks like {name}. The computer can be wrong. Check the crop and ask an expert before using medicine.",
        "action": "Ask Expert", "action_tab": "mycases", "farm": "", "timestamp": scan["timestamp"], "read": False,
        "disease_id": scan["disease_id"], "crop": scan.get("crop_name") or "", "scan_field": scan.get("field_id") or "", "show_until": until.isoformat(),
    }


def _farm_name(field: Dict) -> str:
    return str((field.get("land") or {}).get("village") or field.get("name") or field.get("district") or "")


def _acres(fields: List[Dict], crop: str) -> Optional[float]:
    farms = tuple((float(f["acreage"]), tuple(crop_keys((f.get("season") or {}).get("crop") or ""))) for f in fields if f.get("acreage"))
    return farm_context.About(farms=farms).acres_for(crop)


def _unread_photos(user_id: str) -> List[Dict]:
    try:
        return alert_store.unread_photos(user_id)
    except DatabaseUnavailable:
        return []


def _finish(user_id: str, alerts: List[Dict], unread: List[Dict], language: str) -> List[Dict]:
    """Saves the alerts, adds photo results that were never read, and puts the unread and most serious first."""
    try:
        saved = alert_store.save(user_id, alerts)
        unread = [a for a in unread if a["id"] not in {b["id"] for b in alerts}]
    except DatabaseUnavailable as exc:   # the farmer still gets the alert
        log.warning("alerts not saved error=%s", exc)
        unread, saved = [], {}
    out = []
    for alert in [*alerts, *unread]:
        row = saved.get(alert["id"])
        alert = {**alert, "read": bool(row and row["is_read"])}
        if row and alert["code"] != "photo_result":
            alert["timestamp"] = row["created_at"].isoformat()
        if alert["code"] == "photo_result" and alert.get("disease_id"):
            named = translation_service.LOCALIZED_DISEASE_NAMES.get(language, {}).get(alert["disease_id"], alert["values"]["disease"])
            alert["values"] = {**alert["values"], "disease": named}
            try:
                alert["advice"] = medicine_answer.for_disease(alert["disease_id"], named, language, alert.get("acres"), crop_name=alert.get("crop", ""))
            except Exception as exc:   # the warning matters more than the medicine list
                log.warning("advice not made error=%s", type(exc).__name__)
        out.append(alert)
    return sorted(out, key=lambda a: (a["read"], SEVERITY_ORDER.get(a["severity"], 99)))


@router.get("/my-farms")
def my_farm_alerts(lang: str = "en", user: dict = Depends(_get_current_user)):
    """`unchecked` names the farms whose weather could not be read, so no news is never shown as good news."""
    try:
        return alerts_for(user["user_id"], lang)
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="Farm records are not available right now.") from exc


def alerts_for(user_id: str, language: str = "en") -> Dict:
    fields = field_store.list_fields(user_id)[:MAX_FARMS]
    # One after another on purpose: a new database connection takes seconds, and the free database allows only 15.
    photo, unread = _photo_alert(user_id), _unread_photos(user_id)
    weather = farm_weather.readings(fields) if fields else []
    satellites = [_satellite_alert(f) for f in fields]

    now = datetime.now(timezone.utc).isoformat()
    midnight = datetime.now(INDIA).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    today = datetime.now(INDIA).date().isoformat()
    if photo:
        photo["acres"] = next((f["acreage"] for f in fields if f["field_id"] == photo["scan_field"]), None) or _acres(fields, photo["crop"])
    alerts: List[Dict] = [photo] if photo else []
    for field, (report, _, _), satellite in zip(fields, weather, satellites):
        # Weather is news again each day, but rain on one coming day is told once; a satellite alert only when there is a newer image.
        found = [a if a["code"] == "rain_ahead" else {**a, "id": f"{a['id']}-{today}"} for a in _weather_alerts(report)]
        for alert in found + ([satellite] if satellite else []):
            days = 14 if alert["type"] == "satellite" else 0
            alerts.append({**alert, "id": f"{field['field_id']}-{alert['id']}", "farm_id": field["field_id"], "farm": _farm_name(field),
                           "timestamp": now, "read": False, "show_until": (midnight + timedelta(days=days)).isoformat()})
    return {"alerts": _finish(user_id, alerts, unread, language), "farms": len(fields),
            "unchecked": [_farm_name(f) for f, w in zip(fields, weather) if not w.report],
            "old": [{"farm": _farm_name(f), "at": w.at.isoformat()} for f, w in zip(fields, weather) if w.old]}


def after_scan(user_id: str) -> None:
    """A leaf photo was just checked: its alert is saved at once, and the farmer is called if calls are on."""
    farm_context.forget(user_id)
    try:
        alerts_for(user_id)
        alert_calls.run_due()
    except Exception as exc:   # the farmer already has the result on screen
        log.warning("alert after a photo failed error=%s", type(exc).__name__)


def refresh_all(fields: List[Dict]) -> None:
    """Every hour, so the alerts are in the database before the farmer opens the app or rings."""
    for user_id in dict.fromkeys(f["user_id"] for f in fields if f.get("user_id")):
        try:
            alerts_for(user_id)
        except DatabaseUnavailable:
            return


class ReadRequest(BaseModel):
    ids: List[str] = Field(max_length=100)


@router.post("/read")
def mark_read(payload: ReadRequest, user: dict = Depends(_get_current_user)):
    ids = [i for i in payload.ids if 0 < len(i) <= 200]
    try:
        changed = alert_store.mark_read(user["user_id"], ids)
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="This could not be saved right now.") from exc
    return {"read": changed}


class CallChoice(BaseModel):
    on: bool


@router.get("/calls")
def call_choice(user: dict = Depends(_get_current_user)):
    """`ready` is false while the phone company is not set up, so the page does not promise a call."""
    try:
        return {"on": alert_call_store.agreed(user["user_id"]), "ready": alert_calls.switched_on()}
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="This is not available right now.") from exc


@router.post("/calls")
def choose_calls(payload: CallChoice, user: dict = Depends(_get_current_user)):
    try:
        alert_call_store.set_agreed(user["user_id"], payload.on)
    except DatabaseUnavailable as exc:
        raise HTTPException(status_code=503, detail="This could not be saved right now.") from exc
    return {"on": payload.on, "ready": alert_calls.switched_on()}
