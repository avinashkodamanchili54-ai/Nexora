"""What is already known about a farmer, given to the AI with every question on the web and on the phone.

Fields and acres, the last leaf photo, the saved weather, the usual weather for these dates and the satellite trend.
Only what is stored or measured. Weather never turns into a disease here: that was tested and did not work.
"""

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as TooSlow
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from app.data import field_store, scan_store
from app.data.store import DatabaseUnavailable
from app.data.user_store import get_user
from app.services import evidence_service, farm_weather, field_monitor
from app.services.call_tools import _without_chemicals
from app.services.india_places import state_of
from app.services.knowledge_terms import crop_keys
from app.services.photo_result import is_healthy, is_sure
from app.services.recommendation_service import recommendation_service
from app.services.weather_service import INDIA

log = logging.getLogger("farm_context")

KEEP = 300          # seconds. The phone server is another process, so a change made on the web is seen after this
PHOTO_DAYS = 14
CLIMATE_SECONDS = 1.0   # the first look of the day takes longer. It is then ready for the next question
MAX_FIELDS = 3
_climate_pool = ThreadPoolExecutor(2, thread_name_prefix="climate")


@dataclass(frozen=True)
class About:
    told: str = ""                                   # in English, for the AI
    state: str = ""
    photo: str = ""                                  # "Paddy (Rice) — Rice Blast", only when sure and not healthy
    farms: Tuple[Tuple[float, tuple], ...] = field(default=())   # (acres, crops)
    photo_acres: Optional[float] = None              # of the farm the photo was joined to
    said_acres: Optional[float] = None               # said in this question, so it counts more than what is saved

    def acres_for(self, crop: str = "") -> Optional[float]:
        """The land to work an amount out for, or None when it is not certain which field is meant."""
        if self.said_acres:
            return self.said_acres
        if len(self.farms) == 1:
            return self.farms[0][0]
        same = [acres for acres, crops in self.farms if set(crop_keys(crop)) & set(crops)] if crop else []
        return same[0] if len(same) == 1 else None

    @property
    def crop(self) -> str:
        """The one crop on all their fields, or ''."""
        crops = {c for _, found in self.farms for c in found}
        return crops.pop() if len(crops) == 1 else ""

    def with_said(self, acres: Optional[float]) -> "About":
        return replace(self, said_acres=acres) if acres else self


NOTHING = About()
_kept: Dict[str, Tuple[float, About]] = {}
_locks: Dict[str, threading.Lock] = {}


def forget(*who: str) -> None:
    """After a scan or a saved farm, so the next answer already knows it."""
    for key in who:
        _kept.pop(key, None)


def cached(user_id: str) -> About:
    """What was looked up for this question already. Never asks the database."""
    kept = _kept.get(user_id)
    return kept[1] if kept else NOTHING


def _day(at: datetime) -> str:
    days = (datetime.now(INDIA).date() - at.astimezone(INDIA).date()).days
    return {0: "today", 1: "yesterday"}.get(days, f"{days} days ago")


def _photo(user_id: str) -> Tuple[str, str, str]:
    """(what the AI is told, the sure result, the farm it is from)"""
    scan = scan_store.latest_scan(user_id)
    if not scan or datetime.now(timezone.utc) - scan["created_at"] > timedelta(days=PHOTO_DAYS):
        return "", "", ""
    when, name = _day(scan["created_at"]), scan["disease_name"]
    crop = scan.get("crop_name") or ""
    if is_healthy(scan):
        return f"Last leaf photo, {when}: {crop} leaf looked healthy.", "", ""
    if scan.get("verdict") == "disagrees":
        return f"Last leaf photo, {when}: looked like {name}, but what the farmer saw does not fit. Treat it as not known, give no medicine for it, and offer an expert.", "", ""
    if not is_sure(scan):
        return f"Last leaf photo, {when}: not sure, perhaps {name}. Do not treat it as known; offer another photo or an expert.", "", ""
    known = name if crop_keys(name) else f"{crop} — {name}"
    guidance = recommendation_service.get_guidance(scan["disease_id"])
    steps = _without_chemicals(guidance.organic_controls)[:2] + _without_chemicals(guidance.do_not_do)[:1] if guidance else []
    return (f"Last leaf photo, {when}: looks like {known}. A photo result, not certain."
            + (" What the farmer saw in the field fits it too." if scan.get("verdict") == "agrees" else "")
            + (f" Safe steps from our guide: {' '.join(s.rstrip('.') + '.' for s in steps)}" if steps else "")), known, scan.get("field_id") or ""


def _weather(one: dict) -> List[str]:
    reading = farm_weather.readings([one])[0]
    if not reading.report:
        return []
    r, parts = reading.report, []
    if r.temperature_c is not None and r.humidity_percent is not None:
        parts.append(f"now {round(r.temperature_c)}°C, humidity {round(r.humidity_percent)}%")
    days = [d for d in r.spray_windows[:4] if d.rain_mm is not None]
    if days:
        parts.append("rain forecast " + ", ".join(f"{d.date}: {round(d.rain_mm)} mm" for d in days))
    return [f"Weather at this field: {'; '.join(parts)}."] if parts else []


def _climate(lat: float, lon: float) -> Tuple[List[str], bool]:
    """The second value is False when it did not come in time, so it is asked for again soon."""
    try:
        found = _climate_pool.submit(evidence_service.climate, lat, lon).result(CLIMATE_SECONDS)
    except (TooSlow, Exception):  # noqa: B014 - extra knowledge must never stop an answer
        return [], False
    if not found:
        return [], True
    a, b = found["recent"], found["usual"]
    return [f"Last {found['days']} days here against the same dates in {found['years']} earlier years: temperature {a['temp_c']}°C (usual {b['temp_c']}), "
            f"humidity {a['humidity_percent']}% (usual {b['humidity_percent']}), rain {a['rain_mm']} mm (usual {b['rain_mm']})."], True


def _look(user_id: str) -> Tuple[About, float]:
    lines, state, keep = [], "", KEEP
    fields = field_store.list_fields(user_id)
    photo_line, photo, photo_field = _photo(user_id)
    farms = tuple((float(f["acreage"]), tuple(crop_keys((f.get("season") or {}).get("crop") or ""))) for f in fields if f.get("acreage"))
    for f in fields[:MAX_FIELDS]:
        land, season = f.get("land") or {}, f.get("season") or {}
        parts = [f"Field {f['name']}" if f.get("name") else "Field", f"{float(f['acreage']):g} acres" if f.get("acreage") else "size not known",
                 season.get("crop") or "crop not known"]
        if f.get("days_after_sowing") is not None:
            parts.append(f"sown {f['days_after_sowing']} days ago, {f.get('growth_stage')}")
        place = ", ".join(str(p) for p in (land.get("village"), land.get("mandal"), f.get("district")) if p)
        lines.append(", ".join(parts) + (f", at {place}" if place else "") + ".")
        state = state or state_of(place, f.get("center_lat"), f.get("center_lon"))
    if fields:
        sown = (fields[0].get("season") or {}).get("sowing_date")
        month = int(str(sown)[5:7]) if sown else datetime.now(INDIA).month
        lines.append(f"Season: {'kharif' if 6 <= month <= 10 else 'summer' if month in (4, 5) else 'rabi'}.")
    if state:
        lines.append(f"State: {state}.")
    # Weather of the newest field on the map only: several places together confuse the answer.
    placed = next((f for f in fields if f.get("center_lat") is not None and f.get("center_lon") is not None), None)
    if placed:
        lines += _weather(placed)
        climate, done = _climate(float(placed["center_lat"]), float(placed["center_lon"]))
        lines += climate
        keep = KEEP if done else 20
    for f in fields[:1]:
        seen = field_monitor.saved_result(f)
        if seen and seen.get("available") and seen.get("recent") and seen.get("trend") in ("falling", "steady", "rising"):
            # The trend itself is not given: told it, the AI made up reasons for it. field_answer_service words it.
            lines.append("A recent satellite reading of this field exists. Only the app says what it shows; never say it or explain it yourself.")
    if photo_line:
        lines.append(photo_line)
    return About("\n".join(f"- {line}" for line in lines), state, photo, farms,
                 next((float(f["acreage"]) for f in fields if f["field_id"] == photo_field and f.get("acreage")), None) if photo_field else None), keep


def about(user_id: str = "", phone: str = "") -> About:
    """Everything known, kept for a few minutes. Never raises: a question can be answered without it."""
    key = user_id or phone
    if not key:
        return NOTHING
    with _locks.setdefault(key, threading.Lock()):
        kept = _kept.get(key)
        if kept and time.monotonic() < kept[0]:
            return kept[1]
        try:
            owner = user_id or (get_user(phone) or {}).get("user_id", "")
            found, keep = _look(owner) if owner else (NOTHING, KEEP)
        except DatabaseUnavailable:
            return NOTHING
        except Exception as exc:
            log.warning("farmer not looked up error=%s", type(exc).__name__)
            return NOTHING
        if len(_kept) > 500:
            _kept.clear()
        _kept[key] = (time.monotonic() + keep, found)
        return found


async def ready(user_id: str = "", phone: str = "", wait: float = 2.5) -> About:
    """What is known, if it comes in time. If not, the look goes on and is ready for the next question."""
    look = asyncio.ensure_future(asyncio.to_thread(about, user_id, phone))
    try:
        return await asyncio.wait_for(asyncio.shield(look), wait)
    except asyncio.TimeoutError:
        return NOTHING


RULES = """

What the system already knows about this farmer, checked just now:
{told}
Use what fits the question by yourself, such as their crop, acres, last photo result, weather and usual weather, and do not ask for it again.
Do not read all of it out. Weather and satellite never prove a disease. For the photo result give only the safe steps here or what a tool returns,
and never say from memory that they should spray, or spray at once. If they name another crop or problem, answer about that one.
When a tool result has for_this_land and they asked how much, answer with it at once and ask nothing first: say the amount as the guide has it, then the amount for their acres exactly as written there,
with the acres. If a guide gives a dose for each season, use this farmer's season. Never work an amount out yourself."""


def prompt(known: About) -> str:
    return RULES.format(told=known.told or "- Nothing saved yet.")
