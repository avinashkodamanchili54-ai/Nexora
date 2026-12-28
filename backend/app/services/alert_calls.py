"""Rings a farmer through Exotel and tells them their new farm alerts. Then they can ask questions.

Nothing is called unless ALERT_CALLS=on, the Exotel settings are filled in, and the farmer switched calls on.
Every sentence comes from alert_text.json and measured values. No AI model writes any of it.
"""

import json
import logging
import os
import re
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import httpx

from app.data import alert_call_store, alert_store
from app.services import medicine_answer
from app.services.translation_service import LOCALIZED_DISEASE_NAMES
from app.services.weather_service import INDIA

log = logging.getLogger("alert_calls")

TEXT = json.loads(Path(__file__).with_name("alert_text.json").read_text(encoding="utf-8"))
FIRST_HOUR, LAST_HOUR = 9, 19  # India time. Never wake a farmer
ALERTS_IN_A_CALL = 3
CALL_LIMIT_SECONDS = 180
RING_SECONDS = 30
TOLD_ON_THEIR_CALL = 2  # a farmer who rings us wants to ask, so they hear only the most serious
_refused: Dict[str, date] = {}  # the day the phone company said our account may not make calls


class Exotel(NamedTuple):
    sid: str
    key: str
    token: str
    number: str
    flow: str


def exotel() -> Optional[Exotel]:
    values = [os.getenv(n, "").strip() for n in
              ("EXOTEL_ACCOUNT_SID", "EXOTEL_API_KEY", "EXOTEL_API_TOKEN", "EXOTEL_NUMBER", "EXOTEL_FLOW_ID")]
    return Exotel(*values) if all(values) else None


def switched_on() -> bool:
    return os.getenv("ALERT_CALLS", "").strip().lower() == "on" and exotel() is not None and _refused.get("on") != datetime.now(INDIA).date()


def calls_a_day() -> int:
    """For all farmers together: protects the free credit."""
    try:
        return max(0, int(os.getenv("ALERT_CALLS_A_DAY", "5")))
    except ValueError:
        return 0


def _spoken(values: Dict, language: str) -> Dict:
    """2026-12-28 is read as '28 December' in the farmer's language."""
    out = dict(values)
    if out.get("date"):
        day = date.fromisoformat(out["date"])
        out["date"] = f"{day.day} {TEXT[language]['months'][day.month - 1]}"
    return out


def _sentences(alerts: List[Dict], language: str) -> List[str]:
    t, parts = TEXT[language], []
    for alert in alerts:
        body, values = t["alerts"][alert["code"]], dict(alert["values"])
        disease = alert.get("disease_id")
        if disease:
            values["disease"] = LOCALIZED_DISEASE_NAMES.get(language, {}).get(disease, values["disease"])
            advice = medicine_answer.for_disease(disease, values["disease"], language, alert.get("acres"), limit=1, crop_name=alert.get("crop", ""))
            body = f"{body} {advice}".strip()
        for name, value in _spoken(values, language).items():
            body = body.replace("{{%s}}" % name, str(value))
        parts.append(f"{alert['farm']}: {body}" if alert.get("farm") else body)
    return parts


def words(alerts: List[Dict], language: str) -> str:
    return " ".join([TEXT[language]["hello"], *_sentences(alerts, language), TEXT[language]["ask"]])


def news_for(phone: str, language: str) -> Optional[Dict]:
    """For a farmer who rings us: what they have not read or heard yet. It costs no call."""
    found = alert_store.to_tell(phone, TOLD_ON_THEIR_CALL) if language in TEXT else []
    found = [row for row in found if row["content"].get("code") in TEXT[language]["alerts"]]
    if not found:
        return None
    return {"user_id": found[0]["user_id"], "ids": [row["alert_id"] for row in found],
            "words": " ".join([TEXT[language]["news"], *_sentences([row["content"] for row in found], language)])}


_YES = {"yes", "yeah", "yep", "ok", "okay", "sure", "tell", "అవును", "అవునండి", "ఔను", "ఔనండి", "సరే", "సరేనండి", "ఓకే", "చెప్పు", "చెప్పండి",
        "हाँ", "हां", "जी", "ठीक", "ओके", "बताओ", "बताइए", "बताइये", "बताएं"}
_NO = {"no", "nope", "don't", "dont", "వద్దు", "వద్దండి", "లేదు", "లేదండి", "కాదు", "नहीं", "नही", "मत", "ना"}
_TELL = {"tell", "చెప్పు", "చెప్పండి", "बताओ", "बताइए", "बताइये", "बताएं"}


def wants_news(text: str) -> Optional[bool]:
    """The answer to "shall I tell you?": True, False, or None when the farmer asked something else instead."""
    said = re.sub(r"[.,!?;:\u0964\"()\-]", " ", re.sub("[\u200b-\u200d]", "", text.lower()).replace("\u2019", "'")).split()
    if not said:
        return None
    # "My crop is not growing" also holds a no, so only a short answer that begins with one counts.
    if said[0] in _NO:
        return False if len(said) <= 3 else None
    if _NO.intersection(said):
        return None
    if said[0] in _YES or said[-1] in _TELL:
        return True if len(said) <= 3 or (len(said) <= 6 and _TELL.intersection(said) and said[0] in _YES) else None
    return None


def _new_alerts(user_id: str) -> List[Dict]:
    from app.routers.alerts import alerts_for  # it reads this module's settings
    told = alert_call_store.already_told(user_id) | alert_store.told_ids(user_id)
    return [a for a in alerts_for(user_id)["alerts"] if not a["read"] and a["id"] not in told and a["code"] in TEXT["en"]["alerts"]]


def _line_works() -> bool:
    """No call when our own server cannot answer it."""
    from app.routers.vobiz_phone import public_url
    try:
        return bool(public_url()) and httpx.get(f"{public_url()}/health", timeout=8).json().get("guide_ready") is True
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def _ring(phone: str, call_id: str) -> str:
    """Asks Exotel to ring this number and join it to our call flow. Returns Exotel's call id."""
    e = exotel()
    host = os.getenv("EXOTEL_API_HOST", "").strip() or "api.exotel.com"
    answer = httpx.post(
        f"https://{host}/v1/Accounts/{e.sid}/Calls/connect.json", auth=(e.key, e.token), timeout=15,
        data={"From": f"+91{phone}", "CallerId": e.number, "Url": f"http://my.exotel.com/{e.sid}/exoml/start_voice/{e.flow}",
              "CallType": "trans", "TimeLimit": CALL_LIMIT_SECONDS, "TimeOut": RING_SECONDS, "CustomField": call_id})
    answer.raise_for_status()
    return str(answer.json()["Call"]["Sid"])


def plan(now: Optional[datetime] = None) -> List[Dict]:
    """The calls that are due now. Calls nobody."""
    now = (now or datetime.now(INDIA)).astimezone(INDIA)
    if not FIRST_HOUR <= now.hour < LAST_HOUR:
        return []
    left = calls_a_day() - alert_call_store.calls_on(now.date())
    due = []
    for farmer in alert_call_store.farmers_to_check(now.date()):
        if len(due) >= left:
            break
        phone = re.sub(r"\D", "", farmer["phone"])[-10:]
        if not re.fullmatch(r"[6-9]\d{9}", phone):
            continue
        alerts = _new_alerts(farmer["user_id"])[:ALERTS_IN_A_CALL]  # the most serious come first
        if alerts:
            language = farmer["preferred_language"] if farmer["preferred_language"] in TEXT else "en"
            due.append({"user_id": farmer["user_id"], "phone": phone, "language": language, "day": now.date(),
                        "alert_ids": [a["id"] for a in alerts], "words": words(alerts, language)})
    return due


def run_due() -> int:
    """Makes the calls that are due. Returns how many Exotel accepted."""
    if not switched_on():
        return 0
    due = plan()
    if not due:
        return 0
    if not _line_works():
        log.warning("alert calls wait: the phone line does not answer")
        return 0
    made = 0
    for call in due:
        call_id = uuid.uuid4().hex[:12]
        if not alert_call_store.claim(call_id, call["user_id"], call["day"], call["alert_ids"], call["language"], call["words"]):
            continue
        try:
            alert_call_store.placed(call_id, "ringing", _ring(call["phone"], call_id))
            made += 1
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            answer = getattr(exc, "response", None)
            reason = re.sub(r"\d{5,}", "…", answer.text[:300]) if answer is not None else ""  # never the number
            log.warning("alert call not made error=%s status=%s reason=%s", type(exc).__name__, getattr(answer, "status_code", ""), reason)
            alert_call_store.placed(call_id, "failed")
            if "kyc" in reason.lower():   # no other farmer can be called either, so none is marked as tried
                _refused["on"] = datetime.now(INDIA).date()
                break
    return made
