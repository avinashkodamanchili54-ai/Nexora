"""Which Indian state a farm is in, from its place name or its map position. Works without internet."""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Optional

_DATA = Path(__file__).resolve().parents[1] / "data" / "india_places.json"

# Names farmers and officials use, besides the English state name itself.
_STATE_NAMES = {
    "Andhra Pradesh": "andhra|ఆంధ్ర|आंध्र|ஆந்திர|ಆಂಧ್ರ", "Telangana": "telengana|తెలంగాణ|तेलंगाना|தெலங்கானா|ತೆಲಂಗಾಣ",
    "Tamil Nadu": "tamilnadu|తమిళనాడు|तमिलनाडु|தமிழ்நாடு|தமிழக|ತಮಿಳುನಾಡು", "Karnataka": "కర్ణాటక|कर्नाटक|கர்நாடக|ಕರ್ನಾಟಕ",
    "Kerala": "కేరళ|केरल|கேரள|ಕೇರಳ", "Maharashtra": "మహారాష్ట్ర|महाराष्ट्र|மகாராஷ்டிர|ಮಹಾರಾಷ್ಟ್ರ", "Gujarat": "गुजरात", "Rajasthan": "राजस्थान",
    "Punjab": "పంజాబ్|पंजाब", "Haryana": "हरियाणा", "Uttar Pradesh": "उत्तर प्रदेश", "Madhya Pradesh": "मध्य प्रदेश", "Bihar": "बिहार",
    "Odisha": "orissa|odhisha|ఒడిశా|ओडिशा|उड़ीसा", "West Bengal": "bengal|पश्चिम बंगाल", "Assam": "असम", "Jharkhand": "झारखंड",
    "Chhattisgarh": "chhatisgarh|chattisgarh|छत्तीसगढ़", "Uttarakhand": "uttaranchal|उत्तराखंड", "Himachal Pradesh": "himachal|हिमाचल",
    "Jammu & Kashmir": "jammu and kashmir|jammu|kashmir|जम्मू|कश्मीर", "Ladakh": "लद्दाख", "Goa": "गोवा", "Delhi": "दिल्ली", "Puducherry": "pondicherry",
    "Arunachal Pradesh": "arunachal", "Manipur": "", "Meghalaya": "", "Mizoram": "", "Nagaland": "", "Sikkim": "", "Tripura": "", "Chandigarh": "",
    "Lakshadweep": "", "Andaman & Nicobar Islands": "andaman|nicobar|andaman and nicobar", "Dadra & Nagar Haveli and Daman & Diu": "dadra|daman|diu",
}
# New districts (2016 onwards) and local spellings that the boundary file does not have.
_MORE_PLACES = {
    "Andhra Pradesh": "palnadu|ntr district|konaseema|annamayya|nandyal|bapatla|eluru|anakapalli|parvathipuram|alluri|sri sathya sai|vizag|vijayawada|tirupati|amaravati"
                      "|గుంటూరు|కృష్ణా|విజయవాడ|విశాఖ|గోదావరి|ప్రకాశం|నెల్లూరు|చిత్తూరు|కడప|కర్నూలు|అనంతపురం|శ్రీకాకుళం|విజయనగరం|పల్నాడు|బాపట్ల|ఏలూరు|తిరుపతి|నంద్యాల|తెనాలి|కాకినాడ|రాజమండ్రి",
    "Telangana": "warangal|హైదరాబాద్|వరంగల్|కరీంనగర్|నల్గొండ|ఖమ్మం|నిజామాబాద్|మెదక్|ఆదిలాబాద్|మహబూబ్ ?నగర్",
}


def _pattern(names: str) -> re.Pattern:
    parts = [p for p in unicodedata.normalize("NFC", names).split("|") if p]
    latin, local = [p for p in parts if p.isascii()], [p for p in parts if not p.isascii()]
    return re.compile("|".join(([rf"\b(?:{'|'.join(latin)})\b"] if latin else []) + ([rf"(?<!\w)(?:{'|'.join(local)})"] if local else [])), re.I)


_STATE_RE = {state: _pattern(f"{state.lower()}|{names}") for state, names in _STATE_NAMES.items()}
_MORE_RE = {state: _pattern(names) for state, names in _MORE_PLACES.items()}


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(_DATA.read_text())


def state_named(text: Optional[str]) -> str:
    """The state that a text names. Empty when it names none, or more than one."""
    clean = unicodedata.normalize("NFC", text or "")
    found = [state for state, pattern in _STATE_RE.items() if pattern.search(clean)]
    return found[0] if len(found) == 1 else ""


def _state_at(lat: float, lon: float) -> str:
    for state, rings in _data()["outlines"].items():
        for ring in rings:
            inside = False
            for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
                if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
                    inside = not inside
            if inside:
                return state
    return ""


def state_of(place: Optional[str], lat: Optional[float] = None, lon: Optional[float] = None) -> str:
    """The farm's state, or "" when it is not certain. A state written in the place comes first, then the map, then the town."""
    place = unicodedata.normalize("NFC", place or "")
    if named := state_named(place):
        return named
    if lat is None or lon is None:
        spot = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", place)
        lat, lon = (float(spot[1]), float(spot[2])) if spot else (None, None)
    if lat is not None and (state := _state_at(lat, lon)):
        return state
    for state, pattern in _MORE_RE.items():
        if pattern.search(place):
            return state
    words = re.sub(r"[^a-z ]", " ", place.lower()).split()
    found = {_data()["places"].get(" ".join(words[i : i + n])) for n in (1, 2, 3) for i in range(len(words) - n + 1)} - {None}
    return found.pop() if len(found) == 1 else ""
