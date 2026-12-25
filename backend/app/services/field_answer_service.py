"""Chat and phone answers about satellite images.

The answer is put together from the measured result and fixed sentences. No AI model writes it,
so it cannot contain a number, date or claim that the satellite result does not have.
"""

import json
from pathlib import Path
import re
from typing import List, Optional

from app.services.geospatial_service import geospatial_service

TEXT = json.loads(Path(__file__).with_name("field_text.json").read_text(encoding="utf-8"))
ASKS = re.compile(
    r"satell?ite|\bndvi\b|\bndmi\b|greenness|ఉపగ్రహ|శాటిలైట్|పచ్చదనం|उपग्रह|सैटेलाइट|सेटेलाइट|हरियाली"
    r"|செயற்கைக்கோ|சாட்டிலைட்|ಉಪಗ್ರಹ|ಸ್ಯಾಟಲೈಟ್|ಸ್ಯಾಟೆಲೈಟ್",
    re.IGNORECASE,
)


def is_satellite_question(message: str) -> bool:
    # The app may put a weather summary before the first question. Only the question counts.
    return bool(ASKS.search(message.rsplit("Farmer Question:", 1)[-1]))


def describe(result: dict, language: str, place: str = "") -> str:
    t = TEXT.get(language, TEXT["en"])
    if not result["available"]:
        return t["reasons"][result["reason"]]
    latest, trend = result["latest"], result["trend"]
    year, month, day = latest["date"].split("-")
    where = (t["fieldSummary"].replace("{{acres}}", str(result["acres"])) if result["view"] == "field"
             else t["areaSummary"].replace("{{place}}", place or t["savedPlace"]))
    parts = [f"**{t[trend + 'Title']}.** {t[trend + 'Text']}"]
    if not result["recent"]:
        parts.append(t["stale"].replace("{{days}}", str(latest["days_old"])))
    parts.append(f"{t['lastImage']}: {day}-{month}-{year}. {t['greenness']}: {latest['ndvi']:.2f}. {where}.")
    parts.append(t["note"])
    return "\n\n".join(parts)


def text(name: str, language: str) -> str:
    return TEXT.get(language, TEXT["en"])[name]


def speak(result: dict, language: str, place: str = "") -> str:
    """The same facts as describe(), short enough to listen to."""
    if not result["available"]:
        return describe(result, language)
    t = TEXT.get(language, TEXT["en"])
    year, month, day = result["latest"]["date"].split("-")
    where = (t["fieldSummary"].replace("{{acres}}", str(result["acres"])) if result["view"] == "field"
             else t["areaSummary"].replace("{{place}}", place or t["savedPlace"]))
    parts = [f"{where}.", f"{t[result['trend'] + 'Title']}.", t[result["trend"] + "Text"]]
    if not result["recent"]:
        parts.append(t["stale"].replace("{{days}}", str(result["latest"]["days_old"])))
    return " ".join([*parts, f"{t['lastImage']}: {day}-{month}-{year}."])


def answer(language: str, boundary: Optional[List[tuple]], lat: Optional[float], lon: Optional[float],
           place: str = "", logged_in: bool = True) -> str:
    """boundary is a list of (lon, lat) corners."""
    if not logged_in or not (boundary or (lat is not None and lon is not None)):
        return TEXT.get(language, TEXT["en"])["needField"]
    return describe(geospatial_service.field_health(lat, lon, boundary or None), language, place)
