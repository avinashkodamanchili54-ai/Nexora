"""Which Krishi Vigyan Kendra a farmer should contact, and the number they can ring today.

A KVK is the government's own farm science centre: one per rural district, staffed by scientists
who will look at a crop for free. When the app cannot be certain - the photo is unsure, the
register has no answer, or what the farmer sees contradicts the model - this is where the farmer
goes, and "ask your KVK" means nothing unless the app says which one.

Where the data comes from
-------------------------
`app/data/kvk/kvk_directory.json`, built from ICAR's own state-by-state tables
(icar.org.in/en/node/15019 .. 15056) and kept at `app/data/kvk/raw.txt` so it can be rebuilt.
707 centres, 33 states and union territories, 617 districts.

What this cannot do, and does not pretend to
--------------------------------------------
ICAR's public tables carry addresses, not telephone numbers, and no latitude or longitude. So:

* There is **no "nearest by GPS"**. Matching is by district, which is the unit a KVK is organised
  around anyway; within a state the fallback orders by postal-code closeness, which is a rough
  proxy for distance and is labelled as one.
* There is **no per-centre phone number**. Instead every answer carries the Kisan Call Centre,
  a national toll-free line answered in 22 languages. A number that is always right is worth more
  than 707 numbers that may be years out of date.
"""
import json
import re
from functools import lru_cache
from typing import Dict, List, Optional

from app.config import BASE_DIR

# Kisan Call Centre: Ministry of Agriculture & Farmers Welfare, toll free, 6 a.m. to 10 p.m.,
# answered in the caller's own language. This is the one number that is correct for every farmer
# in the country, which is why it is here rather than in a per-centre field we cannot fill.
KISAN_CALL_CENTRE = {
    "name": "Kisan Call Centre",
    "number": "1800-180-1551",
    "note": "Toll free, 6 a.m. to 10 p.m., answered in your own language.",
}

MAX_RESULTS = 3
_SPACE = re.compile(r"[^a-z0-9]+")


def _key(text: str) -> str:
    return _SPACE.sub(" ", (text or "").lower()).strip()


@lru_cache(maxsize=1)
def _directory() -> List[dict]:
    path = BASE_DIR / "app" / "data" / "kvk" / "kvk_directory.json"
    return json.loads(path.read_text()) if path.exists() else []


@lru_cache(maxsize=1)
def _by_district() -> Dict[str, List[int]]:
    index: Dict[str, List[int]] = {}
    for i, row in enumerate(_directory()):
        if row.get("district"):
            index.setdefault(_key(row["district"]), []).append(i)
    return index


def _pin_distance(a: str, b: str) -> int:
    """How many leading postal digits two PINs share, inverted. A rough stand-in for distance:
    the first two digits are the postal circle, the third the sorting district."""
    if not a or not b:
        return 9
    shared = 0
    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1
    return 6 - shared


def centres_for(place: str = "", state: str = "", pin: str = "") -> List[dict]:
    """KVKs for this farmer, best match first, with how the match was made.

    `place` is whatever the farmer wrote - a district, a town, a village. Only a district match
    is claimed as a district match; everything else is reported as what it is.
    """
    rows = _directory()
    if not rows:
        return []
    place_key, state_key = _key(place), _key(state)

    # 1. The place names a district we have.
    hits = [rows[i] for i in _by_district().get(place_key, [])]
    if not hits and place_key:
        # 2. The place sits inside a district name, or the other way round (Kadapa / Y.S.R. Kadapa).
        hits = [r for r in rows if r["district"] and
                (place_key in _key(r["district"]) or _key(r["district"]) in place_key)]
    if hits:
        return [dict(r, match="district") for r in hits[:MAX_RESULTS]]

    # 3. Nothing matched the district. Offer the farmer's own state, closest postal code first.
    same_state = [r for r in rows if _key(r["state"]) == state_key]
    if same_state:
        if pin:
            same_state.sort(key=lambda r: _pin_distance(pin, r.get("pin", "")))
            return [dict(r, match="same_state_nearby_postcode") for r in same_state[:MAX_RESULTS]]
        return [dict(r, match="same_state") for r in same_state[:MAX_RESULTS]]
    return []


def advice_for(place: str = "", state: str = "", pin: str = "") -> dict:
    """What the app shows wherever it tells a farmer to ask an expert."""
    centres = centres_for(place, state, pin)
    if not centres:
        note = ("We could not work out your district. Ring the Kisan Call Centre and they will "
                "put you through to your own Krishi Vigyan Kendra.")
    elif centres[0]["match"] == "district":
        note = "This is the Krishi Vigyan Kendra for your district. Visiting is free."
    else:
        note = ("No Krishi Vigyan Kendra is listed for your district, so these are the nearest in "
                "your state. Ring the Kisan Call Centre to confirm which one covers you.")
    return {"centres": centres, "note": note, "call_centre": KISAN_CALL_CENTRE}
