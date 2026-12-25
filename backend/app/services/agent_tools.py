"""Everything the agent is allowed to do, in one place.

Three kinds of tool live here, and the difference is enforced by the registry rather than by the
prompt, because a prompt is a request and a registry is a rule:

- **read** - looks something up and returns plain data for the model to explain.
- **client action** - cannot run on the server at all. Opening the camera or changing the page
  belongs to the browser, so the tool returns an instruction the frontend carries out and reports
  back on. This is what lets a farmer say "check my crop" and get a real diagnosis.
- **write** - changes the farmer's records. Every one carries a `confirm` sentence, and
  web_agent_service will not run it until the farmer has said yes to that sentence out loud.

`channels` decides where a tool may be used. The phone deliberately withholds advice the web may
show, because a farmer on a call cannot see a label or re-read a dose. Keeping that as data on the
tool means it cannot be lost by someone forgetting the rule.

Nothing here computes a prediction. Per docs/FIELD_MONITORING_PLAN.md the agent may explain a
stored result and must never make one up, so the field tools read what the daily job wrote and say
"not enough data" when it wrote nothing.
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field as dataclass_field
from typing import Callable, Dict, FrozenSet, List, Optional

from app.data import case_store, field_store, outbreak_store, scan_store, user_store
from app.data.store import DatabaseUnavailable
from app.services import call_safety, call_tools, field_geometry, field_monitor, photo_talk
from app.services.plot_service import PlotsUnavailable, plot_service
from app.services.recommendation_service import recommendation_service

log = logging.getLogger("agent")

WEB_AND_PHONE = frozenset({"web", "phone"})
WEB_ONLY = frozenset({"web"})


@dataclass(frozen=True)
class Context:
    """Who the agent is acting for. A tool may only ever touch this user's own rows."""

    user_id: str
    # user_store.update_user() matches on phone or email, not user_id, so the phone has to travel
    # with the context or a profile change cannot find the account it belongs to.
    phone: str = ""
    language: str = "en"
    channel: str = "web"
    session_id: str = ""
    # The plot this farmer tapped "this is my field" on, in this conversation. Set by code from the
    # browser's answer, never by the model, so the model cannot save an outline nobody confirmed.
    confirmed_plot: Optional[dict] = None
    known: object = None   # farm_context.About: their acres, state and last photo


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[Context, dict], dict]
    writes: bool = False
    client_action: str = ""
    channels: FrozenSet[str] = WEB_AND_PHONE
    # Spoken back to the farmer before a write happens. Written as a question, in the farmer's
    # words, naming what will change. Formatted with the tool's own arguments.
    confirm: str = ""
    # The same question in the farmer's language. English is used where one is missing.
    confirm_in: Dict[str, str] = dataclass_field(default_factory=dict)
    # Arguments and results kept out of the audit log, because they point at one person's land.
    private: bool = False
    # Only works once the farmer has confirmed a plot on the map, so it is not asked about before.
    needs_plot: bool = False

    def schema(self) -> dict:
        """OpenAI-style function schema. llm_service converts this to Gemini's shape."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


SATELLITE_WAIT_SECONDS = 12   # a first read takes about 30 seconds; it goes on while the farmer is told to ask again


def _no_field(field_id: str) -> dict:
    return {"error": f"No field called {field_id} belongs to this farmer.",
            "what_to_do": "Ask which field they mean, or offer to list their fields."}


# --- read tools -------------------------------------------------------------------------

def _my_fields(ctx: Context, args: dict) -> dict:
    fields = field_store.list_fields(ctx.user_id)
    if not fields:
        return {"fields": [], "what_to_do": "The farmer has saved no fields yet. Offer to save one."}
    return {
        "fields": [
            {
                "field_id": f["field_id"],
                "name": f["name"],
                "district": f["district"],
                "acreage": f["acreage"],
                "crop": (f["season"] or {}).get("crop"),
                "sowing_date": str((f["season"] or {}).get("sowing_date") or "") or None,
                "growth_stage": f["growth_stage"],
                "days_after_sowing": f["days_after_sowing"],
                "satellite_can_read": field_monitor.place_of(f) is not None,
                "checked_daily": bool(f.get("consent_monitoring")),
            }
            for f in fields
        ],
        "note": "If satellite_can_read is false, the field has no place on the map yet: offer to find it by its old "
                "survey number, or to open the farm page. Give no reading for it.",
    }


def _field_health(ctx: Context, args: dict) -> dict:
    """What the satellite shows for one of the farmer's own fields, as a finished answer.

    The model once added "the crop may be maturing", which no satellite says. So it does not word
    this answer: `say` is spoken as it is.
    """
    field = field_store.get_field(str(args.get("field_id", ""))[:64], ctx.user_id)
    if not field:
        return _no_field(str(args.get("field_id", "")))
    return {"field": field["name"] or field["field_id"],
            "say": field_monitor.spoken_answer(field, ctx.language, wait=SATELLITE_WAIT_SECONDS),
            "note": "The app speaks this satellite answer itself. Do not repeat it, explain it or add to it. "
                    "Answer only the other parts of the question."}


def _scan_history(ctx: Context, args: dict) -> dict:
    rows = scan_store.list_scans(ctx.user_id, limit=int(args.get("limit", 5) or 5), diagnosed_only=True)
    if not rows:
        return {"scans": [], "what_to_do": "No leaf scan has been done yet. Offer to start one."}
    return {"scans": [{"scan_id": r["scan_id"], "when": r["timestamp"][:10], "disease": r["disease_name"],
                       "confidence": r["confidence"], "severity": r["severity"],
                       "expert_status": r["expert_status"]} for r in rows]}


def _explain_last_scan(ctx: Context, args: dict) -> dict:
    """The most recent stored diagnosis and its guidance. Explains; never re-diagnoses."""
    latest = scan_store.latest_scan(ctx.user_id)
    if not latest:
        return {"scan": None, "what_to_do": "No scan has produced a diagnosis yet. Offer to start one."}
    guidance = recommendation_service.get_guidance(latest["disease_id"])
    return {
        "scan": {"when": latest["timestamp"][:10], "disease": latest["disease_name"],
                 "confidence": latest["confidence"], "severity": latest["severity"],
                 "expert_status": latest["expert_status"]},
        "guidance": None if guidance is None else {
            "symptoms": guidance.symptoms, "causes": guidance.causes,
            "organic_controls": guidance.organic_controls, "preventions": guidance.preventions,
            "do_not_do": guidance.do_not_do,
        },
        "note": "This is a stored result from a photo, not a certain diagnosis, and confidence is "
                "the model's own. Do not give a pesticide name or a dose.",
    }


def _check_last_photo(ctx: Context, args: dict) -> dict:
    """Only starts the check. photo_talk asks the questions and gives the result, never the AI."""
    state, say = photo_talk.begin(ctx.user_id, ctx.language)
    return {"say": say, "photo_check": state}


def _known_diseases() -> Dict[str, str]:
    """Every disease the register actually holds, by id and by lower-cased name."""
    from app.services.recommendation_service import _load_recommendations

    known: Dict[str, str] = {}
    for key, item in _load_recommendations().items():
        known[key.lower()] = key
        if item.get("disease_id"):
            known[str(item["disease_id"]).lower()] = key
        if item.get("name"):
            known[str(item["name"]).lower()] = key
    return known


def _disease_guidance(ctx: Context, args: dict) -> dict:
    """Guidance for a disease the register holds, and only for one it holds.

    recommendation_service.get_guidance() formats any label it is handed, inventing a plausible
    entry for one it does not know. That is right for a label the photo model produced, but here
    the *model* chooses the name, so an unknown one would come back looking like a real diagnosis
    with real symptoms. The name is therefore matched against the register first and anything else
    is refused, which is the same rule as "never report a diagnosis the model did not make".
    """
    asked = str(args.get("disease", ""))[:80].strip()
    key = _known_diseases().get(asked.lower()) or _known_diseases().get(
        asked.lower().replace(" ", "_"))
    if not key:
        return {"error": f"'{asked}' is not a disease in the register.",
                "what_to_do": "Say you do not have guidance for that, and offer a leaf scan so a "
                              "photo can tell you what it actually is."}
    guidance = recommendation_service.get_guidance(key)
    if guidance is None:
        return {"error": "There is no guidance for that name.",
                "what_to_do": "Say you are not sure and offer a leaf scan."}
    return {"name": guidance.name, "crop": guidance.crop, "severity": guidance.severity,
            "symptoms": guidance.symptoms, "causes": guidance.causes,
            "organic_controls": guidance.organic_controls, "preventions": guidance.preventions,
            "do_not_do": guidance.do_not_do}


def _outbreaks(ctx: Context, args: dict) -> dict:
    rows = outbreak_store.list_outbreaks(limit=int(args.get("limit", 5) or 5))
    return {"reports": [{"location": r["location"], "crop": r["crop"], "severity": r["severity"],
                         "symptoms": r["symptom_summary"], "when": r["reported_at"][:10]} for r in rows],
            "note": "These are reports other farmers sent in. They are not confirmed by an expert."}


def plot_choice(details: dict, answer: dict) -> tuple:
    """What the farmer tapped, as (plot or None, what the model is told).

    The browser only names a plot. It is looked up again here, so an outline can come from nowhere
    but the map, and the outline itself is never sent to the model.
    """
    if answer.get("confirmed"):
        found = plot_service.find(details["district"], details["mandal"], details["village"], details["survey_number"])
        plot = next((p for p in found["plots"] if p["id"] == answer.get("plot_id")), None)
        if plot:
            return ({**plot, "village": details["village"], "district": details["district"]},
                    {"confirmed": True,
                     "what_to_do": "The farmer says their farm is in this survey number area. Only one location point will be saved: the "
                                   "area is not their own field, so never give its size. Ask which crop they grow and when it was sown, "
                                   "then use save_my_plot."})
    # A no is answered with a fixed sentence: the model kept asking the farmer to look at the outline again.
    return None, {"confirmed": False, "say_key": "plot_rejected" if answer.get("rejected") else "plot_not_saved"}


def _sounds(name: str) -> str:
    """A place name with the usual spelling differences removed: Kolakaluru and Kolakalur are one village."""
    t = "".join(c for c in name.casefold() if c.isalpha()).replace("w", "v").replace("oo", "u").replace("ee", "i").replace("h", "")
    return re.sub(r"(.)\1+", r"\1", t).removesuffix("u")


def _find_my_plot(ctx: Context, args: dict) -> dict:
    """Finds a plot and hands it to the browser, where the farmer sees the outline and decides."""
    mark = "Offer to open the farm page, where they can mark the corners of their field on the map."
    if str(args.get("number_type", "")).strip().lower() != "old":
        return {"error": "Only an old survey number can be searched.",
                "what_to_do": "If you do not know yet, ask: is it the old survey number, or the new LPM number from the resurvey? "
                              "If it is new, or they are not sure, say it cannot be searched yet. " + mark}
    village, mandal = str(args.get("village", ""))[:80], str(args.get("mandal") or "")[:80].strip().casefold()
    number = str(args.get("survey_number", ""))[:30]
    try:
        found = plot_service.search_village(village)
        exact = [p for p in found if _sounds(p[0]) == _sounds(village)]
        choices = [p for p in exact or found if not mandal or _sounds(p[1]) == _sounds(mandal)] or exact or found
        if not choices:
            return {"error": "No village with this name is on the map.",
                    "what_to_do": "Ask them to say the village name again, or its mandal. The map covers Andhra Pradesh only. " + mark}
        if len(choices) > 1 and mandal:   # two villages of one mandal that sound alike: the exact spelling decides
            choices = [p for p in choices if p[0].casefold() == village.strip().casefold()] or choices
        if len(choices) > 1 or not exact:
            return {"error": "Not sure which village.", "choices": [f"{v}, {m} mandal" for v, m, _ in choices[:5]],
                    "what_to_do": "Ask which one is theirs, then call this tool again with that village and mandal."}
        village, mandal, district = choices[0]
        if not plot_service.find(district, mandal, village, number)["plots"]:
            return {"error": "This number is not on the map for this village.",
                    "what_to_do": "Say the map is old and has gaps, so the number can still be correct. Never guess another. " + mark}
    except PlotsUnavailable:
        return {"error": "Survey number search is not available right now.", "what_to_do": mark}
    return {"opening": "farm", "village": village, "mandal": mandal, "district": district, "survey_number": number,
            "say_key": "check_plot",
            "note": "The survey number area is on the farmer's screen. They look at it and tap yes or no. It is not their own field."}


# --- client actions ---------------------------------------------------------------------

def _start_leaf_scan(ctx: Context, args: dict) -> dict:
    """Opens the camera. The farmer takes the photo; the browser posts it and reports the result."""
    return {
        "opening": "camera",
        "crop_mode": str(args.get("crop_mode", "paddy"))[:20],
        # The sentence itself is not here: it is spoken aloud, so it has to be in the farmer's own
        # language. web_agent_service holds the five translations and swaps this key for one.
        # See docs/CAPTURE_GATE.md for why these particular instructions and not others.
        "say_key": "framing",
        "note": "Buttons to take or upload a photo are now on the farmer's screen. Do not say what the disease "
                "is yet; the result comes back separately. Say what to point at and wait.",
    }


def _open_page(ctx: Context, args: dict) -> dict:
    page = str(args.get("page", "")).strip().lower()
    if page not in PAGES:
        return {"error": f"There is no page called {page}.", "pages": sorted(PAGES)}
    return {"opening": page, "note": "The page is now open. Say in one short sentence what it shows."}


# Exactly the page names App.jsx routes on. Login and register are left out deliberately: the
# agent only runs for a farmer who is already signed in, and sending them to a login screen
# mid-conversation would look like being signed out.
PAGES = {"dashboard", "scanner", "assistant", "history", "radar", "farm", "profile", "cases",
         "mycases", "rootcause", "library", "call", "home"}


# --- write tools, each confirmed out loud first -------------------------------------------

def _save_field(ctx: Context, args: dict) -> dict:
    saved = field_store.save_field(
        user_id=ctx.user_id,
        name=str(args.get("name", ""))[:80] or "My field",
        district=str(args.get("district", ""))[:80],
        acreage=float(args["acreage"]) if args.get("acreage") not in (None, "") else None,
        crop=str(args.get("crop", ""))[:60],
        sowing_date=str(args.get("sowing_date", ""))[:10] or None,
    )
    return {"saved": True, "field_id": saved["field_id"], "name": saved["name"],
            "satellite_can_read": field_monitor.place_of(saved) is not None,
            "note": "Say it is saved. If satellite_can_read is false, offer to find its place by its old survey number."}


NO_PLOT = {"error": "The farmer has not confirmed a plot on the map.",
           "what_to_do": "If the outline is on their screen, ask them to tap 'Yes, this is my field' there. "
                         "Otherwise use find_my_plot first."}


def _save_my_plot(ctx: Context, args: dict) -> dict:
    """Saves one point: the middle of the survey number area where the farmer says the farm is.

    A survey number covers land of many people, so its outline and its acres are not the farmer's and are not kept.
    """
    plot = ctx.confirmed_plot
    if not plot:
        return dict(NO_PLOT)
    saved = field_store.save_field(
        user_id=ctx.user_id,
        name=str(args.get("name") or "")[:80] or plot["village"],
        center_lat=plot["lat"], center_lon=plot["lon"],
        state="Andhra Pradesh",
        district=plot["district"],
        crop=str(args.get("crop") or "")[:60],
        sowing_date=str(args.get("sowing_date") or "")[:10] or None,
    )
    return {"saved": True, "field_id": saved["field_id"], "name": saved["name"],
            "note": "Say the farm location is saved."}


def _village_point(village: str, mandal: str, number: str) -> dict:
    """The middle of a survey number's area, for a farmer who has no screen to look at.

    Returns either {"lat","lon","village","mandal","district"} or an {"error", "what_to_do"} the
    agent can read out. Never guesses a village: two that sound alike are a question, not a coin toss.
    """
    found = plot_service.search_village(village)
    exact = [p for p in found if _sounds(p[0]) == _sounds(village)]
    want_mandal = (mandal or "").strip().casefold()
    choices = [p for p in exact or found if not want_mandal or _sounds(p[1]) == _sounds(want_mandal)] or exact or found
    if not choices:
        return {"error": "No village with this name is on the map.",
                "what_to_do": "Ask them to say the village name again, slowly, and its mandal. "
                              "The map covers Andhra Pradesh only."}
    if len(choices) > 1 and want_mandal:
        choices = [p for p in choices if p[0].casefold() == village.strip().casefold()] or choices
    # One village in the named mandal that almost sounds the same is the one: its name is read back before anything is saved.
    near = len(choices) == 1 and want_mandal and _sounds(choices[0][1]) == _sounds(want_mandal)
    if len(choices) > 1 or not (exact or near):
        return {"error": "Not sure which village.",
                "choices": [f"{v}, {m} mandal" for v, m, _ in choices[:5]],
                "what_to_do": "Read the choices out and ask which one is theirs, then call this tool again."}
    village, mandal, district = choices[0]
    found = plot_service.find(district, mandal, village, number)
    if not found["plots"]:
        return {"error": "This number is not on the map for this village.",
                "what_to_do": "Say the map is old and has gaps, so their number can still be correct. "
                              "Never guess another number. Offer to save the village without it."}
    plot = found["plots"][0]
    return {"lat": plot["lat"], "lon": plot["lon"], "village": village,
            "mandal": mandal, "district": district, "survey_acres": plot.get("acres")}


def _same_land(fields: List[dict], village: str, number: str, subdivision: str) -> Optional[dict]:
    """The farm already saved for this survey number. Two parts of one number are two farms only when both parts are named."""
    for field in fields:
        land = field.get("land") or {}
        part = str(land.get("subdivision") or "")
        if _sounds(str(land.get("village") or "")) == _sounds(village) and str(land.get("survey_no") or "") == number and (
                not part or not subdivision or part.casefold() == subdivision.casefold()):
            return field
    return None


def check_land(args: dict) -> dict:
    """Looks the land up before the farmer is asked for a yes. Returns the same details with the map's own village name, or an error."""
    village, number = str(args.get("village") or "")[:80].strip(), str(args.get("survey_number") or "")[:30].strip()
    if not village or not number:
        return {"error": "The village and the survey number are both needed.", "what_to_do": "Ask for the one that is missing."}
    try:
        acres = float(args.get("acres"))
    except (TypeError, ValueError):
        acres = 0
    if not field_geometry.MIN_ACRES <= acres <= field_geometry.MAX_ACRES:
        return {"error": "The acres are missing or not believable.", "what_to_do": "Ask how many acres are theirs."}
    try:
        place = _village_point(village, str(args.get("mandal") or ""), number)
    except PlotsUnavailable:
        return {"error": "Survey number search is not available right now.",
                "what_to_do": "Offer to save the village, the crop and the acres without it, with save_field."}
    return place if "error" in place else {**args, "village": place["village"], "mandal": place["mandal"], "acres": acres, "survey_number": number}


def _register_land(ctx: Context, args: dict) -> dict:
    """Registers a field from what can be said aloud: village, survey number, and how many acres.

    The outline is a circle of the farmer's own acreage around the middle of the survey number area.
    That is an approximation and is stored as one - see field_geometry. It exists so a farmer with no
    smartphone gets satellite monitoring at all; it is not his measured boundary and the agent is
    told to say so.
    """
    village = str(args.get("village", ""))[:80].strip()
    number = str(args.get("survey_number", ""))[:30].strip()
    if not village or not number:
        return {"error": "The village and the survey number are both needed."}
    try:
        acres = float(args.get("acres"))
    except (TypeError, ValueError):
        return {"error": "How many acres was not understood.",
                "what_to_do": "Ask how many acres of this survey number are his, and call this tool again."}
    if not (field_geometry.MIN_ACRES <= acres <= field_geometry.MAX_ACRES):
        return {"error": f"{acres} acres is not a believable field size.",
                "what_to_do": "Ask again how many acres are his. Do not save a size he did not say."}
    try:
        place = _village_point(village, str(args.get("mandal") or ""), number)
    except PlotsUnavailable:
        return {"error": "Survey number search is not available right now.",
                "what_to_do": "Say it cannot be looked up now and offer to try again later."}
    if "error" in place:
        return place

    ring = field_geometry.circle(place["lat"], place["lon"], acres)
    subdivision = str(args.get("subdivision") or "")[:10]
    known = _same_land(field_store.list_fields(ctx.user_id), place["village"], number, subdivision)
    if known:   # told twice: correct the one we have, never make a copy
        field_store.update_field(known["field_id"], ctx.user_id, {
            "center_lat": place["lat"], "center_lon": place["lon"], "boundary": [[lon, lat] for lon, lat in ring], "acreage": round(acres, 3)})
        return {"saved": True, "already_there": True, "field_id": known["field_id"], "name": known["name"], "village": place["village"],
                "mandal": place["mandal"], "district": place["district"], "survey_number": number, "acres": round(acres, 3),
                "boundary_is_approximate": True, "note": "This farm was saved before. Say it is up to date now."}
    saved = field_store.save_field(
        user_id=ctx.user_id,
        name=place["village"],   # never asked for: an answer about acres was once saved as the name
        center_lat=place["lat"], center_lon=place["lon"],
        boundary=[[lon, lat] for lon, lat in ring],
        state="Andhra Pradesh",
        district=place["district"],
        acreage=round(acres, 3),
        crop=str(args.get("crop") or "")[:60],
        sowing_date=str(args.get("sowing_date") or "")[:10] or None,
    )
    # The paperwork, kept apart from the geometry so neither can be mistaken for the other.
    field_store.set_land(saved["field_id"], ctx.user_id, {
        "state": "Andhra Pradesh", "district": place["district"], "mandal": place["mandal"],
        "village": place["village"], "survey_no": number,
        "subdivision": subdivision,
        "boundary_source": field_geometry.SOURCE,
        "told_by_farmer_not_verified": True,
    })
    return {
        "saved": True, "field_id": saved["field_id"], "name": saved["name"],
        "village": place["village"], "mandal": place["mandal"], "district": place["district"],
        "survey_number": number, "acres": round(acres, 3),
        "boundary_is_approximate": True,
        "note": "Say it is saved, with the village and the acres. Then say plainly that the "
                "location is approximate because it came from the survey number, and that he "
                "should mark his real boundary on the farm page when he can. Do not call it "
                "measured or exact.",
    }


def _daily_check(on: bool):
    def handler(ctx: Context, args: dict) -> dict:
        field = field_store.get_field(str(args.get("field_id", ""))[:64], ctx.user_id)
        if not field or (field["name"] or "") != str(args.get("field_name", "")):   # the farmer agreed to the name they heard
            return _no_field(str(args.get("field_id", "")))
        field_store.update_field(field["field_id"], ctx.user_id, {"consent_monitoring": on})
        return {"saved": True, "field": field["name"], "daily_check": on, "note": "Say it is done."}
    return handler


def _update_my_crop(ctx: Context, args: dict) -> dict:
    crop = str(args.get("crop", ""))[:60].strip()
    if not crop:
        return {"error": "No crop was given."}
    if not ctx.phone:
        return {"error": "The account cannot be identified.",
                "what_to_do": "Say it could not be changed and suggest the profile page."}
    updated = user_store.update_user(ctx.phone, {"crop_type": crop})
    if not updated:
        return {"error": "The account could not be found to update.",
                "what_to_do": "Say it could not be changed and suggest the profile page."}
    return {"saved": True, "crop": updated.get("crop_type"), "note": "Say the crop is now saved."}


def _mark_scan_verified(ctx: Context, args: dict) -> dict:
    scan_id = str(args.get("scan_id", ""))[:64]
    row = scan_store.mark_verified(scan_id, ctx.user_id, str(args.get("disease_id", ""))[:80],
                                   str(args.get("note", ""))[:300])
    if not row:
        return {"error": "That scan does not belong to this farmer."}
    return {"saved": True, "scan_id": row["scan_id"], "status": row["expert_status"],
            "note": "Say the scan is marked, and that an expert may still review it."}


def _report_outbreak(ctx: Context, args: dict) -> dict:
    signal = outbreak_store.add_outbreak(
        location=str(args.get("location", ""))[:80],
        crop=str(args.get("crop", ""))[:60],
        symptom_summary=str(args.get("symptoms", ""))[:300],
        severity=str(args.get("severity", "Moderate"))[:20],
        user_id=ctx.user_id,
    )
    return {"saved": True, "signal_id": signal["signal_id"],
            "note": "Say the report is sent, and that it is not an expert's confirmation."}


def _ask_expert(ctx: Context, args: dict) -> dict:
    """Sends the farmer's problem to an agriculture expert. The yes to the question before it is their agreement to share."""
    if ctx.language not in ("te", "hi", "en"):
        return {"error": "Experts can only reply in Telugu, Hindi or English for now.",
                "what_to_do": "Give the Kisan Call Centre number instead."}
    clean = {k: " ".join(str(args.get(k) or "").split()) for k in ("crop", "crop_age", "symptoms", "place")}
    if len(clean["crop"]) < 2 or len(clean["symptoms"]) < 10:
        return {"error": "The crop or the problem is missing.", "what_to_do": "Ask the farmer for it."}
    if call_safety.emergency(clean["symptoms"]):
        return {"error": "This is an emergency, not a case for an expert.", "what_to_do": "Tell them to call 112 now."}
    try:
        number = case_store.create(language=ctx.language, crop=clean["crop"][:60], crop_age=clean["crop_age"][:60] or "not given",
                                   symptoms=clean["symptoms"][:500], place=clean["place"][:100],
                                   urgent=args.get("urgent") is True, user_id=ctx.user_id)
    except case_store.CaseError:
        return {"error": "Too many cases were sent today.", "what_to_do": "Say to try again tomorrow or call the Kisan Call Centre."}
    return {"saved": True, "case_number": number,
            "note": "Say it was sent, give the case number, and say the expert's reply will appear under Ask an expert."}


# --- the registry -------------------------------------------------------------------------

WEATHER_SECONDS = 600   # the same place is not looked up again within ten minutes
_weather: Dict[str, tuple] = {}


def farm_point(user_id: str) -> Optional[dict]:
    """The farmer's newest field that is on the map, or None. A database that is asleep must not stop the weather."""
    if not user_id:
        return None
    try:
        fields = field_store.list_fields(user_id)
    except Exception as exc:
        log.warning("farm place not read error=%s", type(exc).__name__)
        return None
    placed = [(f, point) for f in fields if (point := field_monitor.place_of(f))]
    if not placed:
        return None
    field, point = max(placed, key=lambda p: str(p[0].get("created_at") or ""))
    land = field.get("land") or {}
    names = [field.get("name"), *(land.get(k) for k in ("village", "mandal") if isinstance(land, dict))]
    lat, lon = point[0], point[1]
    if lat is None or lon is None:   # only an outline was saved
        ring = field["boundary"]
        lon, lat = (sum(corner[i] for corner in ring) / len(ring) for i in (0, 1))
    return {"name": field["name"], "lat": float(lat), "lon": float(lon), "known_as": {str(n).strip().lower() for n in names if n}}


def _wrap_existing(name: str, description: str, parameters: dict, channels=WEB_AND_PHONE) -> Tool:
    """The three tools already proven on phone calls, unchanged, reached through call_tools.run.

    call_tools.run is a coroutine, so the handler is one too. It is never wrapped in asyncio.run():
    that raises inside the agent's own running loop, and would take the whole turn down.
    """

    async def handler(ctx: Context, args: dict) -> dict:
        extra, key = {"known": getattr(ctx, "known", None)}, ""
        if name == "get_weather":
            farm = await asyncio.to_thread(farm_point, ctx.user_id) if ctx else None
            extra["farm"] = farm
            # The farm's point is part of the key, so one farmer never gets the weather of another's farm.
            key = f"{' '.join(str(args.get('place') or '').lower().split())}|{(farm['lat'], farm['lon']) if farm else ''}"
        elif name == "find_registered_medicine":
            extra["language"] = ctx.language
        kept = _weather.get(key)
        if kept and time.monotonic() - kept[0] < WEATHER_SECONDS:
            return kept[1]
        found = json.loads(await call_tools.run(name, json.dumps(args), **extra))
        if key and not found.get("error"):
            if len(_weather) > 200:
                _weather.clear()
            _weather[key] = (time.monotonic(), found)
        return found

    return Tool(name=name, description=description, parameters=parameters, handler=handler,
                channels=channels)


_EXISTING = {t["function"]["name"]: t["function"] for t in call_tools.TOOLS}

REGISTRY: Dict[str, Tool] = {}


def _add(tool: Tool) -> Tool:
    REGISTRY[tool.name] = tool
    return tool


for _name, _fn in _EXISTING.items():
    _add(_wrap_existing(_name, _fn["description"], _fn["parameters"]))

_add(Tool(
    name="get_my_fields",
    description="The farmer's own saved fields, with crop, sowing date and growth stage, and whether "
                "each one has enough detail to be measured by satellite. Use it for 'my field', "
                "'my crop', or before any question about a particular field.",
    parameters={"type": "object", "properties": {}},
    handler=_my_fields,
))

_add(Tool(
    name="get_field_health",
    description="What the satellite shows for one of the farmer's fields: greenness rising, steady or falling, and the "
                "image date. Needs a field_id from get_my_fields. Not a disease diagnosis.",
    parameters={"type": "object", "properties": {
        "field_id": {"type": "string", "description": "field_id from get_my_fields"}},
        "required": ["field_id"]},
    handler=_field_health,
    channels=WEB_ONLY,  # phone calls answer this in call_agent_service, for the number that is calling
))

_add(Tool(
    name="get_scan_history",
    description="The farmer's recent leaf scans and what each one found.",
    parameters={"type": "object", "properties": {
        "limit": {"type": "integer", "description": "How many, 1 to 10"}}},
    handler=_scan_history,
))

_add(Tool(
    name="explain_last_scan",
    description="The farmer's most recent leaf diagnosis and the guidance for it. Use it for "
                "'what did my scan say', or to explain a result again. It reads a stored result "
                "and never makes a new diagnosis.",
    parameters={"type": "object", "properties": {}},
    handler=_explain_last_scan,
))

_add(Tool(
    name="check_last_photo",
    description="Checks the farmer's last leaf photo result against what they see in the field. Use it when they doubt the "
                "result, ask if it is really that disease, or want to be sure before spraying. It asks the farmer the questions itself.",
    parameters={"type": "object", "properties": {}},
    handler=_check_last_photo,
))

_add(Tool(
    name="get_disease_guidance",
    description="Symptoms, causes, organic controls and what not to do for a named crop disease.",
    parameters={"type": "object", "properties": {
        "disease": {"type": "string", "description": "Disease name or id in English, e.g. brown_spot"}},
        "required": ["disease"]},
    handler=_disease_guidance,
))

_add(Tool(
    name="get_outbreaks",
    description="Crop problems other farmers have reported recently, with place and crop.",
    parameters={"type": "object", "properties": {
        "limit": {"type": "integer", "description": "How many, 1 to 10"}}},
    handler=_outbreaks,
))

_add(Tool(
    name="start_leaf_scan",
    description="Opens the camera so the farmer can photograph a leaf and get it diagnosed. Use it "
                "whenever they want their crop checked, or describe spots or damage they can show. "
                "The farmer takes the photo; the result comes back afterwards.",
    parameters={"type": "object", "properties": {
        "crop_mode": {"type": "string", "description": "'paddy' for rice, otherwise 'general'"}}},
    handler=_start_leaf_scan,
    client_action="open_camera",
    channels=WEB_ONLY,   # there is no camera on a phone call
))

_add(Tool(
    name="open_page",
    description="Opens a screen in the app: dashboard, scanner, assistant, history, radar, farm, "
                "profile or cases. Use it when the farmer asks to see or go to something.",
    parameters={"type": "object", "properties": {
        "page": {"type": "string", "description": "One of: " + ", ".join(sorted(PAGES))}},
        "required": ["page"]},
    handler=_open_page,
    client_action="open_page",
    channels=WEB_ONLY,
))

_add(Tool(
    name="save_field",
    description="Saves a new field for this farmer, with its crop and sowing date.",
    parameters={"type": "object", "properties": {
        "name": {"type": "string", "description": "What the farmer calls it, e.g. the north plot"},
        "district": {"type": "string", "description": "District or village in English letters"},
        "acreage": {"type": "number", "description": "Size in acres"},
        "crop": {"type": "string", "description": "Crop in English, e.g. Paddy (Rice)"},
        "sowing_date": {"type": "string", "description": "YYYY-MM-DD. Leave out if the farmer does "
                                                         "not know it; never guess a date."}},
        "required": ["crop"]},
    handler=_save_field,
    writes=True,
    confirm="Shall I save a field called {name} in {district}, {acreage} acres of {crop}?",
    confirm_in={
        "te": "ఈ పొలాన్ని సేవ్ చేయమంటారా? పేరు: {name}, ఊరు: {district}, ఎకరాలు: {acreage}, పంట: {crop}?",
        "hi": "क्या मैं यह खेत सेव कर दूँ? नाम: {name}, जगह: {district}, एकड़: {acreage}, फसल: {crop}?",
        "ta": "இந்த வயலைச் சேமிக்கட்டுமா? பெயர்: {name}, இடம்: {district}, ஏக்கர்: {acreage}, பயிர்: {crop}?",
        "kn": "ಈ ಹೊಲವನ್ನು ಉಳಿಸಲೇ? ಹೆಸರು: {name}, ಸ್ಥಳ: {district}, ಎಕರೆ: {acreage}, ಬೆಳೆ: {crop}?"},
))

_add(Tool(
    name="register_land",
    description=(
        "Registers a farmer's land from what he can say out loud: his village, his old survey "
        "number, and how many acres of it are his. Use this on a phone call, where there is no map "
        "to look at. It finds the survey number's place, saves the field with an approximate "
        "outline of his acreage, and records the survey number. Ask for the village, the survey "
        "number and the acres before calling it."),
    parameters={"type": "object", "properties": {
        "village": {"type": "string", "description": "Revenue village in English letters"},
        "mandal": {"type": "string", "description": "Mandal, if he says it. Helps when two villages sound alike"},
        "survey_number": {"type": "string", "description": "The old survey number, e.g. 123 or 123/2"},
        "subdivision": {"type": "string", "description": "Subdivision such as 4A, if he says one"},
        "acres": {"type": "number", "description": "How many acres of that survey number are his"},
        "crop": {"type": "string", "description": "Crop in English, if he says it"},
        "sowing_date": {"type": "string", "description": "YYYY-MM-DD only if he says it; never guess"}},
        "required": ["village", "survey_number", "acres"]},
    handler=_register_land,
    writes=True,
    confirm="Survey number {survey_number} in {village}, {acres} acres. Shall I register this land?",
    confirm_in={
        "te": "{village} \u0c17\u0c4d\u0c30\u0c3e\u0c2e\u0c02, \u0c38\u0c30\u0c4d\u0c35\u0c47 \u0c28\u0c02\u0c2c\u0c30\u0c4d {survey_number}, {acres} \u0c0e\u0c15\u0c30\u0c3e\u0c32\u0c41. \u0c08 \u0c2d\u0c42\u0c2e\u0c3f\u0c28\u0c3f \u0c28\u0c2e\u0c4b\u0c26\u0c41 \u0c1a\u0c47\u0c2f\u0c2e\u0c02\u0c1f\u0c3e\u0c30\u0c3e?",
        "hi": "{village} \u0917\u093e\u0901\u0935, \u0938\u0930\u094d\u0935\u0947 \u0928\u0902\u092c\u0930 {survey_number}, {acres} \u090f\u0915\u0921\u093c\u0964 \u0915\u094d\u092f\u093e \u092e\u0948\u0902 \u092f\u0939 \u091c\u092e\u0940\u0928 \u0926\u0930\u094d\u091c \u0915\u0930 \u0926\u0942\u0901?",
        "ta": "{village} \u0b95\u0bbf\u0bb0\u0bbe\u0bae\u0bae\u0bcd, \u0b9a\u0bb0\u0bcd\u0bb5\u0bc7 \u0b8e\u0ba3\u0bcd {survey_number}, {acres} \u0b8f\u0b95\u0bcd\u0b95\u0bb0\u0bcd. \u0b87\u0ba8\u0bcd\u0ba4 \u0ba8\u0bbf\u0bb2\u0ba4\u0bcd\u0ba4\u0bc8\u0baa\u0bcd \u0baa\u0ba4\u0bbf\u0bb5\u0bc1 \u0b9a\u0bc6\u0baf\u0bcd\u0baf\u0b9f\u0bcd\u0b9f\u0bc1\u0bae\u0bbe?",
        "kn": "{village} \u0c97\u0ccd\u0cb0\u0cbe\u0cae, \u0cb8\u0cb0\u0ccd\u0cb5\u0cc7 \u0cb8\u0c82\u0c96\u0ccd\u0caf\u0cc6 {survey_number}, {acres} \u0c8e\u0c95\u0cb0\u0cc6. \u0c88 \u0cad\u0cc2\u0cae\u0cbf\u0caf\u0ca8\u0ccd\u0ca8\u0cc1 \u0ca8\u0ccb\u0c82\u0ca6\u0cbe\u0caf\u0cbf\u0cb8\u0cb2\u0cc7?"},
))

_add(Tool(
    name="update_my_crop",
    description="Changes the crop recorded on the farmer's account.",
    parameters={"type": "object", "properties": {
        "crop": {"type": "string", "description": "Crop in English, e.g. Paddy (Rice)"}},
        "required": ["crop"]},
    handler=_update_my_crop,
    writes=True,
    confirm="Shall I change your crop to {crop}?",
    confirm_in={
        "te": "మీ పంటను {crop} గా మార్చమంటారా?", "hi": "क्या मैं आपकी फसल {crop} कर दूँ?",
        "ta": "உங்கள் பயிரை {crop} என மாற்றட்டுமா?", "kn": "ನಿಮ್ಮ ಬೆಳೆಯನ್ನು {crop} ಎಂದು ಬದಲಾಯಿಸಲೇ?"},
))

_add(Tool(
    name="mark_scan_verified",
    description="Records that the farmer has confirmed what one of their scans turned out to be.",
    parameters={"type": "object", "properties": {
        "scan_id": {"type": "string", "description": "scan_id from get_scan_history"},
        "disease_id": {"type": "string", "description": "What it turned out to be, if different"},
        "note": {"type": "string", "description": "Anything the farmer added"}},
        "required": ["scan_id"]},
    handler=_mark_scan_verified,
    writes=True,
    confirm="Shall I record that scan as confirmed?",
    confirm_in={
        "te": "ఆ ఫోటో ఫలితం సరైనదని నమోదు చేయమంటారా?", "hi": "क्या मैं उस फोटो के नतीजे को सही दर्ज कर दूँ?",
        "ta": "அந்தப் புகைப்பட முடிவு சரி என்று பதிவு செய்யட்டுமா?", "kn": "ಆ ಫೋಟೋ ಫಲಿತಾಂಶ ಸರಿ ಎಂದು ದಾಖಲಿಸಲೇ?"},
))

_add(Tool(
    name="report_outbreak",
    description="Sends in a report that a problem is spreading in the farmer's area, so other "
                "farmers nearby can see it.",
    parameters={"type": "object", "properties": {
        "location": {"type": "string", "description": "Village or town in English letters"},
        "crop": {"type": "string", "description": "Crop in English"},
        "symptoms": {"type": "string", "description": "What is being seen, in English"},
        "severity": {"type": "string", "description": "Low, Moderate or High"}},
        "required": ["location", "crop", "symptoms"]},
    handler=_report_outbreak,
    writes=True,
    confirm="Shall I report {symptoms} on {crop} at {location} so nearby farmers can see it?",
    confirm_in={
        "te": "దగ్గరి రైతులు చూసేలా దీన్ని తెలియజేయమంటారా? ఊరు: {location}, పంట: {crop}, సమస్య: {symptoms}?",
        "hi": "क्या मैं यह सूचना भेज दूँ ताकि आसपास के किसान देख सकें? जगह: {location}, फसल: {crop}, समस्या: {symptoms}?",
        "ta": "அருகில் உள்ள விவசாயிகள் பார்க்கும்படி இதைத் தெரிவிக்கட்டுமா? இடம்: {location}, பயிர்: {crop}, பிரச்சினை: {symptoms}?",
        "kn": "ಹತ್ತಿರದ ರೈತರು ನೋಡುವಂತೆ ಇದನ್ನು ತಿಳಿಸಲೇ? ಸ್ಥಳ: {location}, ಬೆಳೆ: {crop}, ಸಮಸ್ಯೆ: {symptoms}?"},
))

_add(Tool(
    name="ask_expert",
    description="Sends the farmer's crop problem to a human agriculture expert, who replies in the app. Use it when the farmer "
                "asks for an expert, or accepts your offer of one. Ask for the crop's age and the place if you do not know them.",
    parameters={"type": "object", "properties": {
        "crop": {"type": "string", "description": "Crop in English"},
        "crop_age": {"type": "string", "description": "Age of the crop as the farmer said it, e.g. 40 days"},
        "symptoms": {"type": "string", "description": "The problem in the farmer's own language and words, with the photo result if there is one"},
        "place": {"type": "string", "description": "Village or town, if known"},
        "urgent": {"type": "boolean", "description": "true only if the farmer says it is spreading fast"}},
        "required": ["crop", "symptoms"]},
    handler=_ask_expert,
    writes=True,
    channels=WEB_ONLY,   # the phone has its own fixed steps for this
    private=True,
    confirm="Crop: {crop}. Problem: {symptoms}. Shall I save this and share it with an agriculture expert?",
    confirm_in={
        "te": "పంట: {crop}. సమస్య: {symptoms}. దీన్ని సేవ్ చేసి వ్యవసాయ నిపుణుడికి పంపమంటారా?",
        "hi": "फसल: {crop}. समस्या: {symptoms}. क्या मैं इसे सेव करके कृषि विशेषज्ञ को भेज दूँ?",
        "ta": "பயிர்: {crop}. பிரச்சினை: {symptoms}. இதைச் சேமித்து வேளாண் நிபுணருக்கு அனுப்பட்டுமா?",
        "kn": "ಬೆಳೆ: {crop}. ಸಮಸ್ಯೆ: {symptoms}. ಇದನ್ನು ಉಳಿಸಿ ಕೃಷಿ ತಜ್ಞರಿಗೆ ಕಳುಹಿಸಲೇ?"},
))


_add(Tool(
    name="find_my_plot",
    description="Finds where a farm is in Andhra Pradesh from its village and OLD survey number, with no GPS, and shows that "
                "survey number's area on their screen to confirm. The area is not the farmer's own field. Use it when they give "
                "a survey number or want their farm found by one. First ask whether the number is the old survey number or the new LPM number.",
    parameters={"type": "object", "properties": {
        "village": {"type": "string", "description": "Village in English letters"},
        "mandal": {"type": "string", "description": "Mandal in English letters, if the farmer said it"},
        "survey_number": {"type": "string", "description": "Exactly as the farmer said it, e.g. 45 or 45/2"},
        "number_type": {"type": "string", "description": "old, new or unknown. 'old' only if the farmer said it is the old number"}},
        "required": ["village", "survey_number", "number_type"]},
    handler=_find_my_plot,
    client_action="confirm_plot",
    channels=WEB_ONLY,  # the farmer has to see the outline
    private=True,
))

_add(Tool(
    name="save_my_plot",
    description="Saves the farm location the farmer has just confirmed on the map with find_my_plot, as one point. Ask for "
                "the crop first, and the sowing date if they know it.",
    parameters={"type": "object", "properties": {
        "crop": {"type": "string", "description": "Crop in English, e.g. Paddy (Rice)"},
        "name": {"type": "string", "description": "What the farmer calls the field"},
        "sowing_date": {"type": "string", "description": "YYYY-MM-DD. Leave out if the farmer does not know it; never guess."}},
        "required": ["crop"]},
    handler=_save_my_plot,
    writes=True,
    channels=WEB_ONLY,
    private=True,
    needs_plot=True,
    confirm="Shall I save your farm location, with {crop}, sown on {sowing_date}?",
    confirm_in={
        "te": "మీ పొలం ఉన్న చోటును సేవ్ చేయమంటారా? పంట: {crop}, విత్తిన తేదీ: {sowing_date}?",
        "hi": "क्या मैं आपके खेत की जगह सेव कर दूँ? फसल: {crop}, बुवाई की तारीख: {sowing_date}?",
        "ta": "உங்கள் பண்ணை இருக்கும் இடத்தைச் சேமிக்கட்டுமா? பயிர்: {crop}, விதைத்த தேதி: {sowing_date}?",
        "kn": "ನಿಮ್ಮ ಹೊಲ ಇರುವ ಸ್ಥಳವನ್ನು ಉಳಿಸಲೇ? ಬೆಳೆ: {crop}, ಬಿತ್ತಿದ ದಿನಾಂಕ: {sowing_date}?"},
))

_ONE_FIELD = {"type": "object", "properties": {
    "field_id": {"type": "string", "description": "field_id from get_my_fields"},
    "field_name": {"type": "string", "description": "Its name, exactly as get_my_fields gives it"}},
    "required": ["field_id", "field_name"]}

_add(Tool(
    name="start_daily_check",
    description="Turns on the daily satellite check of one of the farmer's fields. Offer it after a field with a place is saved. Only when they want it.",
    parameters=_ONE_FIELD,
    handler=_daily_check(True),
    writes=True,
    channels=WEB_ONLY,
    confirm="You can stop it at any time. Shall I check {field_name} by satellite every day and save the readings?",
    confirm_in={
        "te": "{field_name}‌ను రోజూ ఉపగ్రహం ద్వారా చూసి, ఫలితాలు సేవ్ చేయమంటారా? ఎప్పుడైనా ఆపవచ్చు. సరేనా?",
        "hi": "क्या मैं {field_name} को रोज़ उपग्रह से जाँचकर नतीजे सेव करूँ? आप इसे कभी भी रोक सकते हैं।",
        "ta": "{field_name} ஐ தினமும் செயற்கைக்கோள் மூலம் பார்த்து முடிவுகளைச் சேமிக்கட்டுமா? எப்போது வேண்டுமானாலும் நிறுத்தலாம்.",
        "kn": "{field_name} ಅನ್ನು ಪ್ರತಿದಿನ ಉಪಗ್ರಹದಿಂದ ನೋಡಿ ಫಲಿತಾಂಶ ಉಳಿಸಲೇ? ಯಾವಾಗ ಬೇಕಾದರೂ ನಿಲ್ಲಿಸಬಹುದು.",
    },
))

_add(Tool(
    name="stop_daily_check",
    description="Turns off the daily satellite check of one of the farmer's fields.",
    parameters=_ONE_FIELD,
    handler=_daily_check(False),
    writes=True,
    channels=WEB_ONLY,
    confirm="Shall I stop the daily satellite check of {field_name}?",
    confirm_in={
        "te": "{field_name} రోజువారీ ఉపగ్రహ తనిఖీని ఆపమంటారా?",
        "hi": "क्या मैं {field_name} की रोज़ की उपग्रह जाँच बंद कर दूँ?",
        "ta": "{field_name} இன் தினசரி செயற்கைக்கோள் சோதனையை நிறுத்தட்டுமா?",
        "kn": "{field_name} ನ ದೈನಂದಿನ ಉಪಗ್ರಹ ಪರಿಶೀಲನೆ ನಿಲ್ಲಿಸಲೇ?",
    },
))


def for_channel(channel: str) -> List[Tool]:
    return [t for t in REGISTRY.values() if channel in t.channels]


def schemas(channel: str) -> List[dict]:
    return [t.schema() for t in for_channel(channel)]


def get(name: str, channel: str) -> Optional[Tool]:
    tool = REGISTRY.get(name)
    return tool if tool and channel in tool.channels else None


def confirmation_for(tool: Tool, args: dict, language: str = "en") -> str:
    """The sentence the farmer must agree to. Missing details read as 'not given' rather than
    as an empty gap, so the farmer is never asked to approve a blank."""
    if not tool.confirm:
        return ""
    question = tool.confirm_in.get(language) or tool.confirm
    missing = _NOT_GIVEN.get(language, "not given") if language in tool.confirm_in else "not given"
    safe = {k: (v if v not in (None, "") else missing) for k, v in args.items()}
    try:
        return question.format(**{**{k: missing for k in _placeholders(question)}, **safe})
    except (KeyError, IndexError):
        return question


_NOT_GIVEN = {"te": "చెప్పలేదు", "hi": "नहीं बताया", "ta": "சொல்லவில்லை", "kn": "ಹೇಳಿಲ್ಲ"}


def _placeholders(template: str) -> List[str]:
    import string

    return [name for _, name, _, _ in string.Formatter().parse(template) if name]


async def run(tool: Tool, ctx: Context, args: dict) -> dict:
    """Runs one tool and always returns a dict. A crash becomes an error the model can explain.

    A sync handler goes to a thread, because every one of them talks to Postgres and would
    otherwise block the event loop while the farmer waits.
    """
    import asyncio
    import inspect

    try:
        if inspect.iscoroutinefunction(tool.handler):
            return await tool.handler(ctx, args or {})
        return await asyncio.to_thread(tool.handler, ctx, args or {})
    except DatabaseUnavailable:
        return {"error": "The records cannot be reached right now.",
                "what_to_do": "Say the records are not available and to try again shortly."}
    except (ValueError, KeyError, TypeError, AttributeError):
        return {"error": "The tool was called with missing or wrong details."}
    except Exception as exc:  # a tool must never end the conversation
        log.warning("tool %s failed error=%s", tool.name, type(exc).__name__)
        return {"error": "This information is not available right now."}
