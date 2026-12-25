"""Weather for saved farms, kept in the database so it is there when the weather service is not.

Saved weather is always given with the time it was read. Past days are removed, and "now" values
(humidity, temperature) are removed once they are old, so an old number is never shown as today's.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Dict, List, NamedTuple, Optional

from app.data import alert_store
from app.data.store import DatabaseUnavailable
from app.models.schemas import WeatherAlert
from app.services.weather_service import INDIA, weather_service

log = logging.getLogger("farm_weather")

FRESH = timedelta(minutes=50)  # the server looks every hour
NOW_VALUES = timedelta(hours=3)
USABLE = timedelta(hours=48)


class Reading(NamedTuple):
    report: Optional[WeatherAlert]
    at: Optional[datetime]
    old: bool


NOTHING = Reading(None, None, False)


def _place(field: Dict) -> Optional[str]:
    lat, lon = field.get("center_lat"), field.get("center_lon")
    return None if lat is None or lon is None else f"{lat:.5f},{lon:.5f}"


def _ask(field: Dict) -> Optional[WeatherAlert]:
    try:
        report = weather_service.get_alert(lat=field["center_lat"], lon=field["center_lon"])
    except Exception as exc:  # one farm's bad answer must not hide the others
        log.warning("farm weather failed error=%s", type(exc).__name__)
        return None
    return report if report.available else None


def _from_saved(row: Dict, now: datetime) -> Reading:
    age = now - row["fetched_at"]
    if age > USABLE:
        return NOTHING
    report = WeatherAlert(**row["report"])
    today = now.astimezone(INDIA).date().isoformat()
    report.spray_windows = [d for d in report.spray_windows if d.date >= today]
    old = age > NOW_VALUES
    if old:
        report.humidity_percent = report.temperature_c = report.wind_kmh = report.precipitation_mm = None
    return Reading(report, row["fetched_at"], old) if report.spray_windows else NOTHING


def readings(fields: List[Dict]) -> List[Reading]:
    """One for each field, in order. Asks the weather service only when the saved weather is not fresh."""
    now = datetime.now(timezone.utc)
    try:
        saved = alert_store.weather_of([f["field_id"] for f in fields])
    except DatabaseUnavailable:
        saved = {}
    saved = {f["field_id"]: saved[f["field_id"]] for f in fields
             if f["field_id"] in saved and saved[f["field_id"]]["place"] == _place(f)}
    ask = [f for f in fields if _place(f) and (
        f["field_id"] not in saved or now - saved[f["field_id"]]["fetched_at"] > FRESH)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        new = {f["field_id"]: r for f, r in zip(ask, pool.map(_ask, ask)) if r}
    if new:
        try:
            alert_store.save_weather([(f["field_id"], _place(f), now, new[f["field_id"]].model_dump()) for f in ask if f["field_id"] in new])
        except DatabaseUnavailable as exc:
            log.warning("farm weather not saved error=%s", exc)

    def one(field: Dict) -> Reading:
        key = field["field_id"]
        if key in new:
            return Reading(new[key], now, False)
        return _from_saved(saved[key], now) if key in saved else NOTHING
    return [one(f) for f in fields]
