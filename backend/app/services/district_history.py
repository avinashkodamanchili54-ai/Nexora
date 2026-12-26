"""What rice has actually done in a district, from past harvests.

This reports measured history, not a forecast. The distinction is deliberate.

A gradient-boosted model was trained on this same ICRISAT data to predict next season's yield
and to flag a harvest more than 10% below a district's normal. Both were evaluated with the
year held out, which is the only honest split for panel data:

    forecast next year's yield   RMSE 558 against a 3-year-mean baseline of 563  -> no gain
    flag a bad season            walk-forward ROC AUC 0.635, PR AUC 0.275

Neither clears the bar for telling a farmer anything. The forecast does not beat "assume this
year is like the last three", and the flag is 1.6x better than chance at a 20% flag rate. So
no prediction is served here. What is served is the district's own record, which is a fact:
how often rice has fallen short, by how much, and in which year it was worst.

See docs/CROP_YIELD_MODEL.md for the full evaluation.
"""

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger("district_history")

DATA = Path(__file__).resolve().parents[1] / "data" / "yield" / "rice_district_history.json"


@lru_cache(maxsize=1)
def _loaded() -> Dict:
    try:
        return json.loads(DATA.read_text())
    except (OSError, ValueError):
        log.warning("rice district history is missing or unreadable at %s", DATA)
        return {"districts": {}, "source": "", "definition": ""}


def _key(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def for_district(district: str = "", state: str = "") -> Optional[Dict]:
    """One district's rice record. None when that district is not in the ICRISAT tables."""
    rows: Dict[str, Dict] = _loaded().get("districts", {})
    want, in_state = _key(district), _key(state)
    if not want:
        return None
    if in_state and (hit := rows.get(f"{in_state}|{want}")):
        return hit
    # Without a state, accept the district name only when it is unambiguous across India.
    same = [v for k, v in rows.items() if k.split("|", 1)[1] == want]
    return same[0] if len(same) == 1 else None


def summary(district: str = "", state: str = "") -> Dict:
    """The record, phrased for the agent to read out. Says plainly when it does not know."""
    found = for_district(district, state)
    if not found:
        return {
            "known": False,
            "district": district,
            "what_to_do": "Say there is no rice record for this district in the national tables, "
                          "and do not guess. Offer the Krishi Vigyan Kendra instead.",
        }
    rate = found["bad_season_rate"]
    return {
        "known": True,
        "district": found["district"],
        "state": found["state"],
        "years_covered": f"{found['years'][0]}-{found['years'][1]}",
        "seasons_measured": found["seasons_measured"],
        "average_yield_kg_per_hectare": found["average_yield_kg_ha"],
        "bad_seasons": found["bad_seasons"],
        "bad_season_rate_percent": round(rate * 100),
        "roughly": f"about {_in_words(rate)} rice seasons in this district came in more than "
                   f"10% below its own normal",
        "worst_year": found["worst_year"],
        "worst_year_shortfall_percent": found["worst_year_shortfall_percent"],
        "source": _loaded().get("source", ""),
        "this_is_history_not_a_forecast": True,
        "what_to_do": "Read this out as what has happened before, never as what will happen this "
                      "year. It says nothing about this farmer's own field or this season.",
    }


def _in_words(rate: float) -> str:
    """'1 year in 4' reads better on a phone call than '26%'."""
    if rate <= 0:
        return "none of the"
    one_in = round(1 / rate)
    return f"1 in {one_in}" if one_in > 1 else "most"


def districts_in(state: str) -> List[str]:
    """Every district with a rice record in one state, for when a farmer names only their state."""
    want = _key(state)
    return sorted(v["district"] for k, v in _loaded().get("districts", {}).items()
                  if k.split("|", 1)[0] == want)
