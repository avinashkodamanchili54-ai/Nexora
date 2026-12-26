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


# "Is my crop growing well?" Asked of the AI, it once gave a nutrient shortage as the reason, which no image shows.
_GROWTH = re.compile(
    r"\b(?:crop|field|farm|plants?|paddy)\b.{0,30}\b(?:grow(?:ing|th)|healthy|doing|weak(?:er)?)\b|\bhow (?:is|are) my (?:crop|field|farm|plants?|paddy)\b"
    r"|(?:పంట|పొలం|పైరు).{0,25}(?:పెరుగుతోందా|పెరుగుతుందా|ఎదుగుతోందా|ఎదుగుతుందా|ఎలా ఉంది|బాగుందా|బాగా ఉందా)"
    r"|(?:फसल|खेत).{0,25}(?:बढ़ रह|कैस[ाी] है|ठीक है|अच्छ[ाी] है)"
    r"|(?:பயிர்|வயல்).{0,25}(?:வளர்கிறதா|வளருதா|எப்படி இருக்)|(?:ಬೆಳೆ|ಹೊಲ).{0,25}(?:ಬೆಳೆಯುತ್ತಿದೆಯ|ಹೇಗಿದೆ|ಚೆನ್ನಾಗಿದೆಯ)", re.I)
# Anything else in the question needs the AI and its other tools too.
_MORE = re.compile(
    r"weather|rain|water|irrigat|fertili|urea|medicine|spray|price|photo|not growing|how (?:do|can|to)|why|వాతావరణ|వర్ష|వాన|నీరు|నీళ్|ఎరువు|యూరియా|మందు|ధర|ఫోటో|ఎందుకు|ఎలా పెంచ"
    r"|मौसम|बारिश|पानी|खाद|यूरिया|दवा|फोटो|क्यों|வானிலை|மழை|தண்ணீர்|உரம்|மருந்து|ஏன்|ಹವಾಮಾನ|ಮಳೆ|ನೀರು|ಗೊಬ್ಬರ|ಔಷಧ|ಯಾಕೆ", re.I)
_DISEASE = re.compile(r"disease|తెగులు|రోగ|జబ్బు|रोग|बीमारी|நோய்|ರೋಗ", re.I)
_CLAIM = re.compile(
    r"greenness|\bnd[vm]i\b|పచ్చదనం|हरियाली|பசுமை|ಹಸಿರು|satell?ite.{0,60}(?:show|see|tell|indicat|fall|ris|steady)"
    r"|(?:ఉపగ్రహ|శాటిలైట్).{0,60}(?:ప్రకారం|చూప|తగ్గు|పెరుగు)|(?:उपग्रह|सैटेलाइट).{0,60}(?:अनुसार|दिख|घट|बढ़)", re.I)


def only_about_growth(message: str) -> bool:
    """A question the satellite answer covers completely, so the AI is not needed."""
    if _MORE.search(message) or len(message.split()) > 14:
        return False
    return is_satellite_question(message) or bool(_GROWTH.search(message) and not _DISEASE.search(message))


def before_claim(reply: str) -> Optional[str]:
    """What the AI said before it began to explain a satellite image, or None when it did not. The rest is not spoken."""
    said = []
    for sentence in re.split(r"(?<=[.!?\u0964])\s+", reply):
        if _CLAIM.search(sentence):
            return " ".join(said)
        said.append(sentence)
    return None


def with_disease_note(message: str, answer_: str, language: str) -> str:
    return f'{text("noDisease", language)} {answer_}' if _DISEASE.search(message) else answer_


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
