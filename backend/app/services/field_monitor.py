"""Checks saved fields by satellite once a day, and answers from the saved result.

The satellite passes about every 5 days and clouds hide some images, so most daily checks find
nothing new. Those only ask the catalogue for its newest date and read no pixels.

A field without an outline (a survey number gives one point, not the farmer's own land) is read as
a 200 m area around its point, and every answer says so.
"""

import asyncio
import hashlib
import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as NotReady
from datetime import date
from typing import Dict, NamedTuple, Optional

from app.data import field_store, reading_store
from app.data.store import DatabaseUnavailable
from app.services import farm_weather, field_answer_service
from app.services.geospatial_service import RECENT_DAYS, geospatial_service, summarise_trend

log = logging.getLogger("field_monitor")

SAVED_DAYS = 2      # an older saved check is read again when the farmer asks
LOOK_SECONDS = 3600  # the server looks every hour for fields not checked today, so a sleeping computer catches up


class Place(NamedTuple):
    lat: Optional[float]
    lon: Optional[float]
    ring: Optional[list]   # [(lon, lat), ...], or None for the area around the point

    @property
    def key(self) -> str:
        where = self.ring or [(self.lon, self.lat)]
        return hashlib.sha256(json.dumps([[round(x, 6), round(y, 6)] for x, y in where]).encode()).hexdigest()[:24]


def place_of(field: Dict) -> Optional[Place]:
    ring = [(lon, lat) for lon, lat in (field.get("boundary") or [])]
    lat, lon = field.get("center_lat"), field.get("center_lon")
    if len(ring) >= field_store.MIN_CORNERS:
        return Place(lat, lon, ring)
    return Place(lat, lon, None) if lat is not None and lon is not None else None


def _as_of_today(result: Dict) -> Dict:
    """An image gets older every day, and so does the trend made from it."""
    if not result.get("available"):
        return result
    latest = {**result["latest"], "days_old": (date.today() - date.fromisoformat(result["latest"]["date"])).days}
    return {**result, "latest": latest, "recent": latest["days_old"] <= RECENT_DAYS,
            "trend": summarise_trend(result["readings"])}


def _saved(field_id: str, place: Place) -> Optional[Dict]:
    try:
        return reading_store.latest(field_id, place.key)
    except DatabaseUnavailable:
        return None


def _read(field_id: str, place: Place, newest: Optional[date] = None) -> Dict:
    """Reads the images now and saves the result. A failed read never replaces a good one."""
    result = geospatial_service.field_health(place.lat, place.lon, place.ring)
    if result["reason"] != "satellite_unavailable":
        try:
            reading_store.save(field_id, place.key, result, None if result.get("images_failed") else newest)
        except DatabaseUnavailable as exc:
            log.warning("satellite result not saved error=%s", exc)
    return result


# --- answering the farmer ---------------------------------------------------------------

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="satellite")
_running: Dict[str, Future] = {}
_lock = threading.Lock()


def _read_once(field_id: str, place: Place) -> Future:
    """One read at a time for each field, however often the farmer asks."""
    name = f"{field_id}:{place.key}"
    with _lock:
        reading = _running.get(name)
        if reading is None or reading.done():
            reading = _running[name] = _pool.submit(_read, field_id, place)
            for done in [k for k, f in _running.items() if f.done() and k != name]:
                del _running[done]
        return reading


def result_for(field: Dict, wait: float) -> Optional[Dict]:
    """The satellite result, or None when it is still being read. A read goes on after the wait, so asking again works."""
    place = place_of(field)
    row = _saved(field["field_id"], place)
    if row and (date.today() - row["checked_on"]).days <= SAVED_DAYS:
        return _as_of_today(row["result"])
    try:
        result = _read_once(field["field_id"], place).result(timeout=wait)
    except NotReady:
        result = None
    if row and (result is None or result["reason"] == "satellite_unavailable"):
        return _as_of_today(row["result"])
    return result


def saved_result(field: Dict) -> Optional[Dict]:
    """The last saved check of this field, as of today. Never starts a new read."""
    place = place_of(field)
    row = _saved(field["field_id"], place) if place else None
    return _as_of_today(row["result"]) if row else None


def saved_result_at(user_id: str, lat: Optional[float], lon: Optional[float], ring: Optional[list]) -> Optional[Dict]:
    """The saved check for exactly this outline or point, if it is one of this farmer's fields."""
    key = Place(lat, lon, ring or None).key
    try:
        for field in field_store.list_fields(user_id):
            place = place_of(field)
            if place and place.key == key:
                row = _saved(field["field_id"], place)
                return _as_of_today(row["result"]) if row and (date.today() - row["checked_on"]).days <= SAVED_DAYS else None
    except DatabaseUnavailable:
        pass
    return None


def answer_for_caller(user_id: str, language: str, wait: float) -> str:
    """For a phone call: the newest field that has a place. Its name is said when there are several."""
    fields = [f for f in field_store.list_fields(user_id) if place_of(f)] if user_id else []
    if not fields:
        return field_answer_service.text("needField", language)
    name = f"{fields[0]['name']}: " if len(fields) > 1 and fields[0].get("name") else ""
    return name + spoken_answer(fields[0], language, wait)


def spoken_answer(field: Dict, language: str, wait: float) -> str:
    """The whole answer in the farmer's language. No AI model writes any of it."""
    if place_of(field) is None:
        return field_answer_service.text("noPlace", language)
    result = result_for(field, wait)
    if result is None:
        return field_answer_service.text("waiting", language)
    return field_answer_service.speak(result, language, field.get("name") or field.get("district") or "")


# --- the daily check --------------------------------------------------------------------

def check_field(field: Dict) -> str:
    """'done today', 'no new image', 'read' or 'failed'."""
    place = place_of(field)
    row = reading_store.latest(field["field_id"], place.key)
    if row and row["checked_on"] >= date.today():
        return "done today"
    lon, lat = (place.lon, place.lat) if place.ring is None else (
        sum(p[0] for p in place.ring) / len(place.ring), sum(p[1] for p in place.ring) / len(place.ring))
    newest = geospatial_service.newest_image(lon, lat)
    if row and newest and row["newest_image"] == newest:
        reading_store.checked_today(field["field_id"])
        return "no new image"
    return "failed" if _read(field["field_id"], place, newest)["reason"] == "satellite_unavailable" else "read"


def check_all() -> Dict[str, int]:
    """Every field whose farmer agreed, one at a time. One bad field does not stop the rest."""
    counts: Dict[str, int] = {}
    for field in field_store.fields_for_monitoring():
        try:
            outcome = check_field(field)
        except Exception as exc:
            log.warning("daily check failed field=%s error=%s", field["field_id"], type(exc).__name__)
            outcome = "failed"
        counts[outcome] = counts.get(outcome, 0) + 1
    return counts


async def run_daily() -> None:
    """Runs for as long as the server does."""
    while True:
        try:
            counts = await asyncio.to_thread(check_all)
            if set(counts) - {"done today"}:
                log.info("daily field check %s", counts)
            # Kept for the alerts, so they are there when the weather service is not.
            fields = await asyncio.to_thread(field_store.fields_for_monitoring)
            await asyncio.to_thread(farm_weather.readings, fields)
            from app.routers.alerts import refresh_all  # both need this module
            from app.services import alert_calls
            await asyncio.to_thread(refresh_all, fields)
            made = await asyncio.to_thread(alert_calls.run_due)
            if made:
                log.info("alert calls made=%s", made)
        except Exception as exc:
            log.warning("daily field check could not run error=%s", type(exc).__name__)
        await asyncio.sleep(LOOK_SECONDS)
