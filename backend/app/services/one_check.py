"""One check for one farm: the leaf photo, what the farmer sees, and the weather, usual weather and satellite there.

The photo model names the disease. The farmer's answers can support it or raise a doubt. Weather and satellite are
kept beside it and never change it: that was tested and did not work. A doubt holds the medicine back and offers an expert.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from app.data import field_store, scan_store
from app.data.store import DatabaseUnavailable
from app.data import memory_store
from app.services import evidence_service, farm_weather, field_monitor, field_questions, kvk_service, medicine_answer
from app.services.india_places import state_of
from app.services.knowledge_terms import crop_keys
from app.services.photo_result import is_healthy, is_sure
from app.services.recommendation_service import recommendation_service
from app.services.translation_service import translation_service
from app.services.weather_service import INDIA

log = logging.getLogger("one_check")

OWN_QUESTIONS, OTHER_FROM = 2, 0.05   # the model's second guess gets one question when it is at least this likely
LOOK_AGAIN_DAYS = 7                   # a crop is usually looked over once a week
_DOUBT = -0.5                         # both main signs of the disease are missing
ANSWERS = {"yes", "no", "not_sure"}


class NotFound(Exception):
    """This scan or field is not this farmer's."""


def _crops(field: Dict) -> set:
    return set(crop_keys((field.get("season") or {}).get("crop") or ""))


def farm_for(scan: Dict, fields: List[Dict]) -> Optional[Dict]:
    """The farm this photo is from, or None when it is not certain. A wrong farm gives a wrong amount."""
    if scan.get("field_id"):
        return next((f for f in fields if f["field_id"] == scan["field_id"]), None)
    crop = set(crop_keys(scan.get("crop_name") or ""))
    same = [f for f in fields if crop & _crops(f)]
    if len(same) == 1:
        return same[0]
    return fields[0] if len(fields) == 1 and not (crop and _crops(fields[0])) else None


def farm_name(field: Dict) -> str:
    return str(field.get("name") or (field.get("land") or {}).get("village") or field.get("district") or "")


def questions(scan: Dict, language: str) -> List[Dict]:
    """Two signs of the photo result, and one of the model's next guess when that is a real possibility."""
    if is_healthy(scan):
        return []
    asked = field_questions.questions_for(scan["disease_id"], language)[:OWN_QUESTIONS]
    for other in (scan.get("top_candidates") or [])[1:2]:
        if (other.get("confidence") or 0) >= OTHER_FROM:
            asked += field_questions.questions_for(other.get("disease_id") or "", language)[:1]
    return asked


def judge(scan: Dict, answers: Dict[str, str]) -> Tuple[str, Optional[Dict]]:
    """("agrees" | "disagrees" | "undecided" | "", the other problem the farmer's own yes points to)"""
    answers = {k: v for k, v in answers.items() if v}
    if not answers:
        return "", None
    candidates = scan.get("top_candidates") or []
    if not candidates or candidates[0].get("disease_id") != scan["disease_id"]:
        candidates = [{"disease_id": scan["disease_id"], "disease_name": scan["disease_name"]},
                      *[c for c in candidates if c.get("disease_id") != scan["disease_id"]]]
    found = field_questions.weigh(candidates, answers)
    if found["verdict"] == "disagrees" or found["support"].get(scan["disease_id"], 0) <= _DOUBT:
        other = found.get("farmer_points_to")
        # Only a sign the farmer did see may point somewhere. "No" to everything points nowhere.
        return "disagrees", other if other and found["support"].get(other["disease_id"], 0) > 0 else None
    return found["verdict"], None


def _status(scan: Dict) -> str:
    if is_healthy(scan):
        return "healthy"
    if scan.get("verdict") == "disagrees":
        return "doubt"
    if not is_sure(scan):
        return "unsure"
    return "agrees" if scan.get("verdict") == "agrees" else "likely"


def _keep_what_was_decided(user_id: str, out: Dict, field: Optional[Dict]) -> None:
    """Write the diagnosis and the dose to the farm's long record.

    Only what the code concluded, never what the model might say about it later. A note that
    cannot be written must not cost the farmer their answer, so memory_store swallows its own
    failures and this adds nothing on top.
    """
    field_id = (field or {}).get("field_id")
    if out["status"] in ("agrees", "likely") and out["disease_name"]:
        memory_store.remember(user_id, "disease", out["disease_name"],
                              f"Photo checked against the field: {out['status']}.",
                              field_id=field_id, scan_id=out["scan_id"], source="one_check")
    if out.get("medicine"):
        memory_store.remember(user_id, "medicine", out["disease_name"], out["medicine"],
                              field_id=field_id, scan_id=out["scan_id"], source="register")
    if out.get("satellite"):
        memory_store.remember(user_id, "monitoring", "satellite",
                              f"Greenness {out['satellite']['trend']} as at {out['satellite']['date']}.",
                              field_id=field_id, source="field_monitor")


def _conditions(field: Dict) -> Dict:
    """Weather, usual weather and satellite of this farm now. Measured values only."""
    kept: Dict = {"at": datetime.now(timezone.utc).isoformat()}
    report = farm_weather.readings([field])[0].report
    if report:
        kept["weather"] = {"temp_c": report.temperature_c, "humidity_percent": report.humidity_percent}
    if field.get("center_lat") is not None and field.get("center_lon") is not None:
        climate = evidence_service.climate(float(field["center_lat"]), float(field["center_lon"]))
        if climate:
            kept["climate"] = {k: climate[k] for k in ("days", "years", "recent", "usual")}
    seen = field_monitor.saved_result(field)
    if seen and seen.get("available") and seen.get("latest"):
        kept["satellite"] = {"trend": seen.get("trend"), **{k: seen["latest"].get(k) for k in ("date", "ndvi", "ndmi")}}
    return kept


def keep_conditions(user_id: str, scan_id: str) -> None:
    """After the answer is sent: joins the photo to its farm when that is certain, and keeps the conditions there."""
    try:
        scan = scan_store.get_scan(scan_id, user_id)
        field = scan and farm_for(scan, field_store.list_fields(user_id))
        if field:
            scan_store.save_check(scan_id, user_id, field_id=field["field_id"], conditions=_conditions(field))
    except Exception as exc:   # the farmer already has the result
        log.warning("conditions not kept error=%s", type(exc).__name__)


def run(user_id: str, scan_id: str = "", language: str = "en", answers: Optional[Dict[str, str]] = None, field_id: str = "") -> Dict:
    """The one answer for a photo. New answers and a chosen farm are saved with it."""
    scan = scan_store.get_scan(scan_id, user_id) if scan_id else scan_store.latest_scan(user_id)
    if not scan or not scan["disease_id"]:
        raise NotFound("scan")
    fields = field_store.list_fields(user_id)
    if field_id:
        if not any(f["field_id"] == field_id for f in fields):
            raise NotFound("field")
        scan["field_id"] = field_id
    field = farm_for(scan, fields)

    asked = questions(scan, language)
    said = {k: v for k, v in (answers or {}).items() if k in {q["key"] for q in asked} and v in ANSWERS}
    given = {**(scan.get("answers") or {}), **said}
    scan["verdict"], other = judge(scan, given)
    if said or field_id:
        scan_store.save_check(scan["scan_id"], user_id, field_id=field["field_id"] if field else None,
                              answers=given, verdict=scan["verdict"])

    status = _status(scan)
    guidance = recommendation_service.get_guidance(scan["disease_id"])
    name = translation_service.localize(guidance, language, 1.0)[0].name if guidance else scan["disease_name"]
    name = name.split(" — ")[-1]
    acres = float(field["acreage"]) if field and field.get("acreage") else None
    seen = field_monitor.saved_result(field) if field else None
    out = {
        "scan_id": scan["scan_id"], "status": status, "disease_id": scan["disease_id"], "disease_name": name,
        "farm": {"id": field["field_id"], "name": farm_name(field), "acres": acres} if field else None,
        "farms": [{"id": f["field_id"], "name": farm_name(f), "acres": f.get("acreage")} for f in fields],
        "questions": asked, "answers": given,
        "points_to": (other or {}).get("disease_name") or "",
        "medicine": medicine_answer.for_disease(scan["disease_id"], name, language, acres, crop_name=scan.get("crop_name") or "")
                    if status in ("agrees", "likely") else "",
        "satellite": {"trend": seen["trend"], "date": seen["latest"]["date"]}
                     if seen and seen.get("available") and seen.get("recent") and seen.get("trend") in ("falling", "steady", "rising") else None,
        "look_again_on": (datetime.now(INDIA).date() + timedelta(days=LOOK_AGAIN_DAYS)).isoformat(),
        "ask_expert": status in ("doubt", "unsure"),
        "kvk": None,
    }
    _keep_what_was_decided(user_id, out, field)
    if out["ask_expert"]:
        land = (field or {}).get("land") or {}
        place = str(land.get("district") or (field or {}).get("district") or "")
        out["kvk"] = kvk_service.advice_for(place, state_of(place, (field or {}).get("center_lat"), (field or {}).get("center_lon")), "")
    return out
