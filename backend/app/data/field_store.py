"""A farmer's fields and the seasons grown on them.

Until now a farmer owned exactly one field, because it was a JSON blob inside users.farm_profile.

Every read here is filtered by user_id in the SQL itself, not after the rows come back, so a field
belonging to someone else cannot be returned by mistake.
"""

import uuid
from typing import Dict, List, Optional, Tuple

from app.data.store import database
from app.services import growth_stage

# A field the satellite cannot measure. Four corners is the minimum for an area; three describes a
# triangle the drawing tools produce by accident when a corner is dropped.
MIN_CORNERS = 4

FIELD_COLUMNS = (
    "field_id, user_id, name, center_lat, center_lon, boundary, state, district, land, "
    "acreage, irrigated, consent_monitoring, created_at, updated_at"
)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def list_fields(user_id: str) -> List[Dict]:
    """Every field this farmer owns, newest first, each with its current season attached."""
    with database() as run:
        fields = run(
            f"SELECT {FIELD_COLUMNS} FROM public.fields WHERE user_id = %s ORDER BY created_at DESC",
            user_id,
        )
        if not fields:
            return []
        seasons = run(
            """
            SELECT DISTINCT ON (field_id) season_id, field_id, crop, variety, sowing_date, harvest_date
            FROM public.seasons WHERE field_id = ANY(%s)
            ORDER BY field_id, sowing_date DESC NULLS LAST, created_at DESC
            """,
            [f["field_id"] for f in fields],
        )
    by_field = {s["field_id"]: s for s in seasons}
    return [_with_season(f, by_field.get(f["field_id"])) for f in fields]


def get_field(field_id: str, user_id: str) -> Optional[Dict]:
    with database() as run:
        rows = run(
            f"SELECT {FIELD_COLUMNS} FROM public.fields WHERE field_id = %s AND user_id = %s",
            field_id,
            user_id,
        )
        if not rows:
            return None
        seasons = run(
            """
            SELECT season_id, field_id, crop, variety, sowing_date, harvest_date FROM public.seasons
            WHERE field_id = %s ORDER BY sowing_date DESC NULLS LAST, created_at DESC LIMIT 1
            """,
            field_id,
        )
    return _with_season(rows[0], seasons[0] if seasons else None)


def _with_season(field: Dict, season: Optional[Dict]) -> Dict:
    item = dict(field)
    item["boundary"] = field.get("boundary") or []
    item["season"] = dict(season) if season else None
    sowing = str(season["sowing_date"]) if season and season.get("sowing_date") else None
    days, stage = growth_stage.compute(sowing)
    item["days_after_sowing"], item["growth_stage"] = days, stage
    item["usable_for_prediction"], item["not_usable_because"] = usable_for_prediction(item)
    return item


def usable_for_prediction(field: Dict) -> Tuple[bool, str]:
    """Whether this field has enough detail to be measured at all.

    Decided from the row every time rather than stored, so editing an outline cannot leave a stale
    yes behind. The monitoring plan requires a field to be marked "not enough for predictions"
    rather than quietly given a guessed answer.
    """
    corners = len(field.get("boundary") or [])
    if corners < MIN_CORNERS:
        return False, f"the field outline has {corners} corners, and {MIN_CORNERS} are needed to measure an area"
    season = field.get("season") or {}
    if not season.get("crop"):
        return False, "no crop is recorded for this field"
    if not season.get("sowing_date"):
        return False, "no sowing date is recorded, so the growth stage is unknown"
    return True, ""


def save_field(
    user_id: str,
    name: str = "",
    center_lat: Optional[float] = None,
    center_lon: Optional[float] = None,
    boundary: Optional[list] = None,
    state: str = "",
    district: str = "",
    acreage: Optional[float] = None,
    irrigated: Optional[bool] = None,
    consent_monitoring: bool = False,
    crop: str = "",
    variety: str = "",
    sowing_date: Optional[str] = None,
) -> Dict:
    """Creates a field and, when a crop is given, its first season. Returns the saved field."""
    import json

    field_id = _new_id("fld")
    with database() as run:
        run(
            """
            INSERT INTO public.fields (field_id, user_id, name, center_lat, center_lon, boundary,
                                       state, district, acreage, irrigated, consent_monitoring)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            field_id, user_id, name.strip(), center_lat, center_lon, json.dumps(boundary or []),
            state.strip(), district.strip(), acreage, irrigated, consent_monitoring,
        )
        if crop.strip():
            run(
                """
                INSERT INTO public.seasons (season_id, field_id, crop, variety, sowing_date)
                VALUES (%s, %s, %s, %s, %s)
                """,
                _new_id("ssn"), field_id, crop.strip(), variety.strip(), sowing_date or None,
            )
    return get_field(field_id, user_id)


def set_land(field_id: str, user_id: str, land: Dict) -> Optional[Dict]:
    """Records the revenue-register reference for a field: survey number, village, mandal.

    Kept in its own column, never merged into the geometry. `land` is what the farmer says the
    paperwork reads; `boundary` is where the crop is. One is a claim, the other a measurement, and
    the day they are mixed is the day the app starts asserting a plot is his because a register
    says so.
    """
    import json

    with database() as run:
        run("""UPDATE public.fields SET land = %s, updated_at = now()
               WHERE field_id = %s AND user_id = %s""",
            json.dumps(land, ensure_ascii=False), field_id, user_id)
    return get_field(field_id, user_id)


def update_field(field_id: str, user_id: str, updates: Dict) -> Optional[Dict]:
    """Changes only the columns named here. Anything else in `updates` is ignored."""
    import json

    allowed = {"name", "center_lat", "center_lon", "boundary", "state", "district",
               "acreage", "irrigated", "consent_monitoring"}
    wanted = {k: v for k, v in updates.items() if k in allowed}
    if not wanted:
        return get_field(field_id, user_id)
    names = list(wanted)  # only names from `allowed` can reach the SQL
    values = [json.dumps(wanted[n]) if n == "boundary" else wanted[n] for n in names]
    with database() as run:
        run(
            f"""UPDATE public.fields SET {', '.join(f'{n} = %s' for n in names)}, updated_at = now()
                WHERE field_id = %s AND user_id = %s""",
            *values, field_id, user_id,
        )
    return get_field(field_id, user_id)


def add_season(field_id: str, user_id: str, crop: str, variety: str = "",
               sowing_date: Optional[str] = None) -> Optional[Dict]:
    if not get_field(field_id, user_id):
        return None
    with database() as run:
        run(
            "INSERT INTO public.seasons (season_id, field_id, crop, variety, sowing_date) VALUES (%s, %s, %s, %s, %s)",
            _new_id("ssn"), field_id, crop.strip(), variety.strip(), sowing_date or None,
        )
    return get_field(field_id, user_id)


def fields_for_monitoring() -> List[Dict]:
    """Fields the daily job may read: the farmer consented, and an outline or a point is saved.

    Consent is checked in the SQL so a field can never be read by the job because some later
    filter was forgotten.
    """
    with database() as run:
        rows = run(
            f"SELECT {FIELD_COLUMNS} FROM public.fields WHERE consent_monitoring IS TRUE ORDER BY created_at"
        )
        if not rows:
            return []
        seasons = run(
            """
            SELECT DISTINCT ON (field_id) season_id, field_id, crop, variety, sowing_date, harvest_date
            FROM public.seasons WHERE field_id = ANY(%s)
            ORDER BY field_id, sowing_date DESC NULLS LAST, created_at DESC
            """,
            [r["field_id"] for r in rows],
        )
    by_field = {s["field_id"]: s for s in seasons}
    ready = [_with_season(r, by_field.get(r["field_id"])) for r in rows]
    return [f for f in ready if len(f["boundary"]) >= MIN_CORNERS
            or (f["center_lat"] is not None and f["center_lon"] is not None)]
