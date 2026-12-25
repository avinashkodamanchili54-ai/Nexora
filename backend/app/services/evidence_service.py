"""What we can look up by ourselves about a scanned leaf: the weather, what is usual for these dates, and our documents.

None of it changes the diagnosis or its confidence. Weather was tested against 15,670 district-weeks of farmer
calls and did not predict rice blast (docs/GEOSPATIAL_PLAN.md), so it is shown as a fact and nothing more.
"""

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import List, Optional

from app.models.schemas import DiseaseGuidance
from app.services.call_safety import names_pesticide
from app.services.india_places import state_of
from app.services.knowledge_service import knowledge_service
from app.config import DATA_DIR
from app.services.knowledge_terms import crop_keys, pest_keys
from app.services.weather_service import WEATHER_UNAVAILABLE, WeatherError, weather_service

DAYS, YEARS = 14, 10
MIN_DAYS, MIN_YEARS = 10, 8  # fewer than this and we show nothing instead of a shaky average
FIELDS = {"temp_c": "temperature_2m_mean", "humidity_percent": "relative_humidity_2m_mean", "rain_mm": "precipitation_sum"}
GENERIC = {"smut", "leaf spot", "blight", "wilt", "rot"}  # false smut is not leaf smut
MAX_PASSAGES, MAX_LETTERS = 3, 400
# A sign to look for or a thing to do. Variety tables and headings name the disease too, and help nobody.
_USEFUL = re.compile(r"symptom|patch|lesion|spots? |avoid|remov|uproot|destroy|burn|clip|drain|neem|astram|resistant variet|seed treat|threshold|spray", re.I)
_NOT_ADVICE = re.compile(r"Contingency Plan", re.I)  # district planning tables

KEEP = 15 * 60  # seconds a farm's weather is reused
_climate: dict = {}
# Ten years of daily weather costs hundreds of the free service's daily requests, so it is kept on disk: a server restart
# used to fetch it again every time. The result holds a farm's place, so it stays in local_data, which is never committed.
CLIMATE_FILE = DATA_DIR / "climate_cache.json"
log = logging.getLogger("evidence")
_weather: dict = {}
_lock = threading.Lock()


# --- Weather and climate ------------------------------------------------------

def _window(daily: dict, end: date) -> Optional[dict]:
    """Averages for the 14 days up to `end`. None when a value is missing on too many days."""
    index = {day: i for i, day in enumerate(daily.get("time") or [])}
    rows = [index[d] for n in range(DAYS) if (d := (end - timedelta(days=n)).isoformat()) in index]
    out = {}
    for name, field in FIELDS.items():
        values = daily.get(field) or []
        got = [values[i] for i in rows if i < len(values) and values[i] is not None]
        if len(got) < MIN_DAYS:
            return None
        # Rain is a total, so missing days are filled with the average of the others.
        out[name] = sum(got) / len(got) * (DAYS if name == "rain_mm" else 1)
    return out


def _from_disk() -> dict:
    try:
        return json.loads(CLIMATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _to_disk(place: str, entry: dict) -> None:
    kept = {k: v for k, v in _from_disk().items() if v["end"] == entry["end"]}   # yesterday's are no longer used
    try:
        CLIMATE_FILE.write_text(json.dumps({**kept, place: entry}), encoding="utf-8")
    except OSError as exc:
        log.warning("climate not kept error=%s", type(exc).__name__)


def _same_day(day: date, year: int) -> date:
    return day.replace(year=year, day=28) if (day.month, day.day) == (2, 29) else day.replace(year=year)


def climate(lat: float, lon: float, today: Optional[date] = None) -> Optional[dict]:
    """The last 14 days beside the same dates in the previous 10 years, from one source so they can be compared."""
    end = (today or date.today()) - timedelta(days=1)
    key = (round(lat, 2), round(lon, 2), end)
    with _lock:
        if key in _climate:
            return _climate[key]
        kept = _from_disk().get(f"{key[0]},{key[1]}")
        if kept and kept["end"] == end.isoformat():
            return _climate.setdefault(key, kept["found"])
    start = _same_day(end, end.year - YEARS) - timedelta(days=DAYS)
    data = weather_service._fetch_json(
        f"https://archive-api.open-meteo.com/v1/archive?latitude={key[0]}&longitude={key[1]}"
        f"&start_date={start}&end_date={end}&daily={','.join(FIELDS.values())}&timezone=auto", timeout=8.0)
    daily = (data or {}).get("daily") or {}
    recent = _window(daily, end)
    past = [w for y in range(1, YEARS + 1) if (w := _window(daily, _same_day(end, end.year - y)))]
    if not recent or len(past) < MIN_YEARS:
        return None  # not stored, so the next scan tries again
    found = {
        "days": DAYS, "years": len(past),
        "recent": {k: round(v, 1) for k, v in recent.items()},
        "usual": {k: round(sum(p[k] for p in past) / len(past), 1) for k in FIELDS},
    }
    with _lock:
        if len(_climate) > 500:
            _climate.clear()
        _climate[key] = found
        _to_disk(f"{key[0]},{key[1]}", {"end": end.isoformat(), "found": found})
    return found


def weather(location: str, lat: Optional[float], lon: Optional[float]) -> dict:
    key = (location, lat, lon)
    with _lock:
        kept = _weather.get(key)
    if kept and time.monotonic() - kept[0] < KEEP:
        return kept[1]
    found = _weather_now(location, lat, lon)
    if found.get("now") and found.get("climate"):  # a failed lookup is tried again next time
        with _lock:
            if len(_weather) > 500:
                _weather.clear()
            _weather[key] = (time.monotonic(), found)
    return found


def _weather_now(location: str, lat: Optional[float], lon: Optional[float]) -> dict:
    try:
        place = weather_service._resolve(location, lat, lon)
    except WeatherError as exc:
        return {"available": False, "reason": exc.reason}
    with ThreadPoolExecutor(2) as pool:
        now = pool.submit(weather_service.get_alert, place.label, place.lat, place.lon)
        past = pool.submit(climate, place.lat, place.lon)
        now, past = now.result(), past.result()
    if not now.available and not past:
        return {"available": False, "reason": WEATHER_UNAVAILABLE}
    rain = [d.rain_mm for d in now.spray_windows[:3]]
    return {
        "available": True, "place": place.label, "source": now.source or "Open-Meteo",
        "now": {"temp_c": now.temperature_c, "humidity_percent": now.humidity_percent} if now.available else None,
        "next_3_days_rain_mm": round(sum(rain), 1) if len(rain) == 3 and None not in rain else None,
        "climate": past,
    }


# --- Our own documents --------------------------------------------------------

def disease_names(name: str) -> set:
    """'Paddy (Rice) — Dead Heart' gives 'dead heart'. Used to check that a passage is about this disease."""
    name = name.split("—")[-1]
    parts = [re.sub(r"\(.*?\)", " ", name), *re.findall(r"\((.*?)\)", name)]
    crops = r"\b(?:rice|paddy|tomato|potato|chilli|pepper|maize|corn|apple|grape|orange|peach|cherry|squash|strawberry|virus)\b|/"
    out = {" ".join(re.sub(crops, " ", p.lower()).split()) for p in parts}
    return {n for n in out if len(n) > 3 and n not in GENERIC}


def _is_about(text: str, guidance: DiseaseGuidance) -> bool:
    low = " ".join(text.lower().split())
    disease = any(re.search(rf"\b{re.escape(n)}", low) for n in disease_names(guidance.name)) or bool(
        (set(pest_keys(guidance.name)) - GENERIC) & set(pest_keys(text)))
    label = f"{guidance.crop} {guidance.name}"
    crops = set(crop_keys(label))
    crop = bool(crops & set(crop_keys(text))) if crops else any(
        w in low for w in re.findall(r"cherry|squash|strawberry|peach|raspberry|blueberry", label.lower()))
    return disease and crop


def _plain_advice(text: str, guidance: DiseaseGuidance) -> str:
    """The sentences without pesticides, from where the disease is named until the text moves on to another crop or
    disease. Products come from the register only."""
    parts = [" ".join(p.split()) for p in re.split(r"(?<=[.;!?])\s+|\n\s*[•\-]\s*", text)]
    parts = [p for p in parts if p and "(amount removed)" not in p and not names_pesticide(p)]
    names, keys = disease_names(guidance.name), set(pest_keys(guidance.name)) - GENERIC
    start = next((i for i, p in enumerate(parts) if any(n in p.lower() for n in names) or keys & set(pest_keys(p))), None)
    if start is None:
        return ""
    crops, out = set(crop_keys(f"{guidance.crop} {guidance.name}")), ""
    for part in parts[start:]:
        other_crop = set(crop_keys(part)) - crops and not crops & set(crop_keys(part))
        other_disease = pest_keys(part) and not keys & set(pest_keys(part)) and not any(n in part.lower() for n in names)
        if (out and len(out) + len(part) > MAX_LETTERS) or other_crop or (out and other_disease):
            break
        out = f"{out} {part}".strip()
    out = re.sub(r"Name of the item: |/ ?non-negotiables|S\. No\.: \d+;?|-(?:;|$)|;$", "", out)  # table headings, not advice
    out = " ".join(out.split())
    return out if 40 <= len(out) <= 2 * MAX_LETTERS and _USEFUL.search(out) else ""


def knowledge(guidance: DiseaseGuidance, state: str, sure: bool) -> dict:
    if guidance.disease_id == "normal" or "healthy" in guidance.disease_id:
        return {"passages": [], "products": []}
    # Call-centre answers are left to the chat and the phone: they are nearly all product names with the amounts taken out.
    # A dose for the wrong disease is worse than none, so the register is only read for a sure result.
    kinds = ("state_guide", "guide") + (("register",) if sure else ())
    hits = knowledge_service.search(f"{guidance.name} symptoms and management", guidance.crop or "", kinds, state)
    passages: List[dict] = []
    products: List[dict] = []
    for hit in hits:
        if _NOT_ADVICE.search(hit.title) or not _is_about(f"{hit.section} {hit.text}", guidance):
            continue
        if hit.collection == "register":
            products.append({"text": hit.text, "source": hit.source})
        elif text := _plain_advice(hit.text, guidance):
            passages.append({"text": text, "source": hit.source})
    return {"passages": passages[:MAX_PASSAGES], "products": products[:2]}


def gather(guidance: DiseaseGuidance, farm: dict, sure: bool) -> dict:
    location, lat, lon = farm.get("location") or "", farm.get("center_lat"), farm.get("center_lon")
    if lat is None or lon is None:
        lat = lon = None
    with ThreadPoolExecutor(2) as pool:
        sky = pool.submit(weather, location, lat, lon)
        books = pool.submit(knowledge, guidance, state_of(location, lat, lon), sure)
        return {"weather": sky.result(), **books.result()}
