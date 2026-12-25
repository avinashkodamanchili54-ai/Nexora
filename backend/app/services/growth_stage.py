"""How far the crop has come, worked out from the sowing date in one place.

The stage changes the advice a farmer is given, so it is derived on the server from the date and
never accepted from the browser: a page that still held an old value could otherwise store a stage
that does not match the date beside it.
"""
from datetime import date, datetime
from typing import Optional, Tuple

UNKNOWN_STAGE = "Sowing date not given"
MAX_SEASON_DAYS = 400


def compute(sowing_date_str: Optional[str]) -> Tuple[Optional[int], str]:
    """Days since sowing and the stage, or (None, UNKNOWN_STAGE) when we were not told."""
    try:
        sown = datetime.strptime((sowing_date_str or "").strip(), "%Y-%m-%d").date()
    except Exception:
        return None, UNKNOWN_STAGE
    days = (date.today() - sown).days
    if not 0 <= days <= MAX_SEASON_DAYS:   # a future date, or older than any season, tells us nothing
        return None, UNKNOWN_STAGE
    if days <= 20:
        stage = "Seedling / Nursery"
    elif days <= 55:
        stage = "Vegetative / Tillering"
    elif days <= 85:
        stage = "Reproductive / Flowering"
    else:
        stage = "Ripening / Maturity"
    return days, stage


def applied_to(farm_profile: dict) -> dict:
    """A copy of the profile with the stage recomputed from its own sowing date."""
    out = dict(farm_profile or {})
    days, stage = compute(out.get("sowing_date"))
    out["days_after_sowing"], out["growth_stage"] = days, stage
    return out
