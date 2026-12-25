"""The facts the call agent may look up. Each tool returns plain data for the model to explain."""

import asyncio
import json
import logging
import re
from datetime import date
from typing import List, Optional

from app.data.disease_db import DISEASE_DB
from app.services.call_safety import fertiliser_amount, mentions_chemical_advice, names_fertiliser, names_pesticide
from app.services.india_places import state_named, state_of
from app.services.knowledge_service import knowledge_service, without_amounts
from app.services.knowledge_terms import crop_keys, pest_keys, preparation_names, restricted_in
from app.services import field_amount, medicine_answer
from app.services.weather_service import weather_service

log = logging.getLogger("call_agent")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Weather now and a 5-day rain and wind forecast for a place in India. Use it for any question "
                "about weather, rain, or whether to spray or irrigate on a day."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {
                        "type": "string",
                        "description": "Village or town, then district or state, in English letters. Example: Tenali, Andhra Pradesh. Leave it out for the farmer's own farm.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_crop_problem",
            "description": (
                "Possible diseases for a crop from the symptoms, with causes, prevention and what not to do. "
                "Use it when the farmer describes damage, spots, colour change or insects on a crop, or names a disease. "
                "Local names: అగ్గి తెగులు or झोंका = blast; ఎండాకు తెగులు or जीवाणु झुलसा = bacterial leaf blight; "
                "గోధుమ మచ్చ or भूरा धब्बा = brown spot; పాము పొడ or शीथ ब्लाइट = sheath blight; టుంగ్రో = tungro; గజ్జి తెగులు = canker; ఎండు తెగులు or उकठा = wilt; కుళ్ళు తెగులు = rot; బూడిద తెగులు = powdery mildew; సిగటోక = sigatoka."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "crop": {"type": "string", "description": "Crop name in English, for example rice or tomato"},
                    "symptoms": {"type": "string", "description": "Symptoms and any disease name, translated to English. Example: brown oval spots on leaves"},
                },
                "required": ["crop", "symptoms"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_farming_guide",
            "description": (
                "Government farming guides, a rice research report and past Kisan Call Centre answers. Use it for any farming "
                "question that is not a disease or the weather: varieties, sowing time, soil health, compost, mulching, "
                "seed treatment, spacing, watering, flower drop, harvest, and preparations such as neemastra, "
                "jeevamrit and beejamrit. Not for prices, schemes or chemical pesticides."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question in English. Example: how to prepare jeevamrit"},
                    "crop": {"type": "string", "description": "Crop name in English, or empty when it is not about one crop"},
                    "place": {"type": "string", "description": "The farmer's district or state in English if it is known, otherwise empty"},
                },
                "required": ["question"],
            },
        },
    },
]

GUIDE_SECONDS = 4  # a caller hears silence meanwhile
# In old call-centre answers these were true only then: prices, loans and schemes.
_OUTDATED = re.compile(r"subsid|scheme|loan|insurance|price|market|\brs\b|₹", re.I)


# Sprays are a few grams or millilitres in a litre of water. "25 ml/litre" is usually 2.5 with its point lost in the scan.
MOST_PER_LITRE = 10
_PER_LITRE = re.compile(r"(\d+(?:\.\d+)?) ?(?:g|gms?|grams?|ml)\.? ?(?:/|per|in|in one|in 1|in a) ?(?:1 ?)?(?:l|lt|lit|litre|liter)\b", re.I)


def _speakable(hit, text: str) -> str:
    """The passage as the agent may use it, or ''. Guides keep their medicines and doses: the reply is checked against them.

    A passage that recommends a banned or restricted product is left out. Old call-centre answers and the 2007-08 report keep
    the medicine but lose the amount, because their doses are out of date. A guide loses it too when a dose looks misprinted.
    """
    text = getattr(hit, "full", "") or text
    if restricted_in(text):
        return ""
    if hit.collection == "kcc" and (len(hit.text) < 25 or _OUTDATED.search(f"{hit.section} {text}")):
        return ""
    if hit.collection in ("kcc", "report") and (mentions_chemical_advice(text) or fertiliser_amount(text)):
        return without_amounts(text)
    if names_pesticide(text) and any(float(n) > MOST_PER_LITRE for n in _PER_LITRE.findall(text)):
        return without_amounts(text)
    return text


TOOLS.append(medicine_answer.TOOL)


def _outlook(rain_mm: Optional[float], wind_kmh: Optional[float]) -> str:
    """Rain and wind in separate words. Same limits as the app's spray table."""
    if rain_mm is None or wind_kmh is None:
        return "forecast incomplete"
    rain = "rain" if rain_mm >= 2 else "a little rain" if rain_mm >= 0.5 else "almost no rain" if rain_mm > 0 else "no rain"
    wind = "strong wind" if wind_kmh >= 20 else "moderate wind" if wind_kmh >= 14 else "light wind"
    return f"{rain}, {wind}"


_COMMON_WORDS = {"the", "and", "with", "from", "are", "crop", "plant", "plants", "leaf", "leaves", "have", "has", "into"}


def _day_name(day: str) -> str:
    """'today' and 'tomorrow' in words, so the model does not have to work out dates."""
    try:
        when = date.fromisoformat(day)
    except ValueError:
        return day
    return {0: "today", 1: "tomorrow"}.get((when - date.today()).days, when.strftime("%A %d %B"))


def _weather(place: str, farm: Optional[dict] = None) -> dict:
    """`farm` is the farmer's own saved map point. It is used when no place is named, or when the place named is the farm's."""
    named = place.split(",")[0].strip().lower()
    own = bool(farm) and (not named or named in farm["known_as"])
    if not own and not named:
        return {"error": "The farm has no place on the map yet.", "what_to_do": "Ask for the nearest village or town and the district. "
                "Say that saving the farm on the map lets you check its weather directly."}
    alert = weather_service.get_alert(location=farm["name"], lat=farm["lat"], lon=farm["lon"]) if own else weather_service.get_alert(location=place)
    if not alert.available:
        return {"error": alert.message, "what_to_do": "Say you cannot check the weather. Ask for a nearby town if the place was not found."}
    return {
        "place": alert.location,
        "now": {
            "temperature_c": alert.temperature_c,
            "humidity_percent": alert.humidity_percent,
            "rain_mm": alert.precipitation_mm,
            "wind_kmh": alert.wind_kmh,
        },
        "days": [
            {"day": _day_name(str(d.date)), "max_temp_c": d.max_temp_c, "rain_mm": d.rain_mm, "wind_kmh": d.wind_kmh,
             "outlook": _outlook(d.rain_mm, d.wind_kmh)}
            for d in alert.spray_windows
        ],
        "instructions_for_you_never_read_aloud": "This is a forecast, not a promise. Do not say spraying is safe, good or recommended. Say the rain and wind, and that rain or strong wind wastes the spray. The farmer decides.",
    }


def _words(text: str) -> set:
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower())} - _COMMON_WORDS


def _without_chemicals(lines: Optional[List[str]]) -> List[str]:
    return [line for line in lines or [] if not mentions_chemical_advice(line)]


def _crop_problem(crop: str, symptoms: str) -> dict:
    if not re.search(r"[a-z]{3}", crop.lower()) or not re.search(r"[a-z]{3}", symptoms.lower()):
        return {"error": "Translate the crop and the symptoms to English and call this tool again."}
    crop_words = _words(crop)
    if crop_words & {"paddy", "rice"}:
        crop_words |= {"paddy", "rice"}
    asked = _words(symptoms)
    scored = []
    for item in DISEASE_DB.values():
        if "healthy" in item["disease_id"] or not crop_words & _words(item["crop"]):
            continue
        # A disease name is stronger evidence than one shared symptom word.
        score = len(asked & _words(" ".join(item["symptoms"]))) + 2 * len(asked & (_words(item["name"]) - crop_words))
        if score >= 2:
            scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if not scored:
        return {"matches": [], "what_to_do": "No match. Say you are not sure and suggest a leaf photo in the app or an agriculture officer."}
    return {
        "matches": [
            {
                "name": item["name"],
                "symptoms": item["symptoms"],
                "causes": _without_chemicals(item.get("causes")),
                "prevention": _without_chemicals(item.get("preventions")),
                "do_not": _without_chemicals(item.get("do_not_do")),
            }
            for _, item in scored[:3]
        ],
        "note": "These are possible causes, not a diagnosis. Not yet reviewed by an expert. If two fit, ask one question to tell them apart.",
    }


# The right month depends on the state. An old answer with no state once gave Guntur the wrong chilli season.
_TIMING = re.compile(r"\bwhen\b|\bseason|\bmonth|\btime\b.{0,30}\b(?:sow|plant|transplant|harvest)|\b(?:sow|plant|transplant|harvest)\w*\b.{0,30}\b(?:time|date)", re.I)


_GUIDE_NOTE = ("For a medicine or a fertiliser, copy its name in English letters, the number in digits, the unit, and whether it is per acre, hectare or "
               "litre, exactly as the passage has them. Never convert. An old answer without an amount: give the name only. "
               "Use only the passage that answers the question, and only its amounts and preparations. If passages differ, follow the first and do not mix them. "
               "If the answer is not here, say you are not sure. Trust a guide more than a past call-centre answer. If past answers disagree, "
               "or it depends on the state, say so and ask for the state. For a recipe, say the ingredients first, then ask if the farmer wants the steps. "
               "For cow dung say ఆవు పేడ in Telugu and गोबर in Hindi.")


def _farming_guide(question: str, crop: str, place: str = "") -> dict:
    if not re.search(r"[a-z]{3}", question.lower()):
        return {"error": "Translate the question to English and call this tool again."}
    passages, left_out, wanted = [], False, set(preparation_names(question))
    farm_state = state_named(question) or state_of(place)
    for hit in knowledge_service.search(question, crop=crop, only=("guide",) if wanted else ("state_guide", "guide", "kcc", "report"), state=farm_state):
        # A named preparation gets only its own recipe, never a similar one.
        if wanted and not wanted & set(preparation_names(hit.section)):
            continue
        if hit.collection == "kcc" and _TIMING.search(question) and (not farm_state or farm_state not in hit.state.split(", ")):
            continue
        text = re.sub(r"\bflour of gram\b|\bgram flour\b", "pulse flour", hit.text, flags=re.I)  # the pulse, not the weight
        text = _speakable(hit, text)
        if not text:
            left_out = True
            continue
        source = f"Past Kisan Call Centre answer, may be old{f', given in {hit.state}' if hit.state else ' or for another state'}" if hit.collection == "kcc" else hit.source
        passages.append({"about": hit.section, "text": text[:3000], "source": source})
    if not passages:
        reason = "The guides answer this only with a banned medicine or an outdated price. If the crop and the problem are known, call find_registered_medicine." if left_out else "The guide does not answer this."
        return {"passages": [], "what_to_do": f"{reason} Do not answer from memory. Say you are not sure and give the Kisan Call Centre number."}
    return {
        "passages": passages,
        "note": _GUIDE_NOTE,
    }


def warm_up() -> None:
    """Loads the search model, which takes several seconds the first time."""
    knowledge_service.search("compost", only=("guide",))


# Problems a farmer calls by name. A list of symptoms is not one: the guides must not be used to guess a disease.
_NAMED_PROBLEM = re.compile(r"\b(leaf ?curl\w*|armyworm|\w*borers?|\w*hoppers?|aphids?|thrips|white ?fl(?:y|ies)|mites?|mealy ?bugs?|\w*worms?|"
                            r"wilt\w*|blight|blast|mildew|rust|smut|damping off|\w* ?rot|mosaic|tungro|nematodes?|canker|sigatoka|scab|gummosis|anthracnose)\b", re.I)


# The model sometimes passes the local name on, or only spells it in English letters.
_LOCAL_NAMES = {re.compile(k, re.I): v for k, v in {
    r"గజ్జి ?(?:తెగులు)?|gaj+i(?: ?tegul\w*)?": "canker", r"ఎండు ?తెగులు|en?du ?tegul\w*|उकठा|ukh?tha": "wilt", r"అగ్గి ?తెగులు|aggi ?tegul\w*": "blast",
    r"బూడిద ?తెగులు|budida ?tegul\w*": "powdery mildew", r"కుళ్ళు ?తెగులు|కుళ్లు ?తెగులు|kullu ?tegul\w*": "rot", r"సిగటోక|सिगाटोका": "sigatoka"}.items()}


def _in_english(problem: str) -> str:
    for name, english in _LOCAL_NAMES.items():
        problem = name.sub(english, problem)
    return problem


async def _nothing() -> list:
    return []


async def _doses(crop: str, place: str) -> List[dict]:
    """The state's own passages that print nitrogen, phosphorus and potash for this crop. Another state's dose is not used."""
    state = state_named(place) or state_of(place)
    if not state:
        return []

    def look() -> List[dict]:
        hits = knowledge_service.search(f"Recommended dose of fertilizers N, P2O5 and K2O kg/ha for {crop}", crop=crop, only=("state_guide",), state=state)
        return [{"about": h.section, "text": text[:3000], "source": h.source} for h in hits
                if state in h.state.split(", ") and crop in crop_keys(f"{h.section} {h.text}") and field_amount.has_npk(h.text) and (text := _speakable(h, h.text))][:2]
    return await asyncio.wait_for(asyncio.to_thread(look), GUIDE_SECONDS)


_THIS_PROBLEM = re.compile(r"\b(this|that|the|my|current) (crop )?(disease|problem|infection)\b", re.I)


def _with_photo(question: str, known) -> str:
    """"How do I control this disease" is searched with the name the leaf photo gave."""
    if known and known.photo and _THIS_PROBLEM.search(question) and not pest_keys(question):
        return f"{question} ({known.photo})"
    return question


async def _guide(question: str, crop: str, place: str = "") -> dict:
    return await asyncio.wait_for(asyncio.to_thread(_farming_guide, question, crop, place), GUIDE_SECONDS)


async def run(name: str, raw_arguments: str, language: str = "en", limit: int = 3, farm: Optional[dict] = None, known=None) -> str:
    """Always returns JSON text. A bad request or a crash becomes an error the model can explain.
    `known` is what farm_context has about this farmer: it adds their state to a search and works amounts out for their acres."""
    async def guide(question: str, crop: str, place: str = "") -> dict:
        place, keys = place or (known.state if known else ""), crop_keys(crop)
        # The words of a question about urea find pages that only mention urea. A second, fixed search finds the page with the dose.
        dose = names_fertiliser(question) and len(keys) == 1
        found, more = await asyncio.gather(_guide(question, crop, place), _doses(keys[0], place) if dose else _nothing())
        if more:
            found = {**found, "passages": [*more, *[p for p in found.get("passages") or [] if p not in more]][:6]}
            found.setdefault("note", _GUIDE_NOTE)
            found.pop("what_to_do", None)
        acres = known.acres_for(crop) if known else None
        amounts = field_amount.from_guides([p["text"] for p in more or found.get("passages") or []], acres) if acres else []
        if names_fertiliser(question):   # a page can also hold amounts for a fish pond or for seed
            amounts = [a for a in amounts if a["guide_says"].startswith("N :") or names_fertiliser(a["guide_says"])]
        return {"for_this_land": amounts, **found} if amounts else found

    try:
        arguments = json.loads(raw_arguments or "{}")
        if name == "get_weather":
            result = await asyncio.to_thread(_weather, str(arguments.get("place") or "")[:100], farm)
        elif name == "find_crop_problem":
            crop, symptoms = str(arguments["crop"])[:60], _in_english(str(arguments["symptoms"])[:300])
            result = _crop_problem(crop, symptoms)
            if result.get("matches") == [] and _NAMED_PROBLEM.search(symptoms):
                found = await guide(f"{symptoms} management in {crop}", crop)   # not in our disease list, but the guides may have it
                result = found if found.get("passages") else result
        elif name == "search_farming_guide":
            result = await guide(_with_photo(str(arguments["question"])[:300], known), str(arguments.get("crop") or "")[:60], str(arguments.get("place") or "")[:80])
        elif name == "find_registered_medicine":
            crop, problem = str(arguments["crop"])[:60], _in_english(str(arguments["problem"])[:200])
            result = await asyncio.to_thread(medicine_answer.look_up, crop, problem, language, limit, known.acres_for(crop) if known else None)
            if (not result.get("say") or medicine_answer.not_in_register(result["say"])) and re.search(r"[a-z]{3}", crop.lower()) and re.search(r"[a-z]{4}", problem.lower()):
                found = await guide(f"{problem} control in {crop}", crop)   # not in the register: what do the state guides say
                result = found if found.get("passages") else result
        else:
            result = {"error": "This tool does not exist."}
    except (ValueError, KeyError, TypeError, AttributeError):
        result = {"error": "The tool was called with missing or wrong details."}
    except Exception as exc:  # a tool must never end the call
        log.warning("tool %s failed error=%s", name, type(exc).__name__)
        result = {"error": "This information is not available right now."}
    return json.dumps(result, ensure_ascii=False)
