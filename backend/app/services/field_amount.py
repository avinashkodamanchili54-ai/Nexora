"""How much a farmer needs for their own land. Code does this sum, never the AI: one wrong digit can burn a crop.

A dose for a hectare or an acre, as a guide or the register prints it, times the acres. The result is rounded down,
so it can never be more than what was printed.
"""

import math
import re
from typing import List, Optional

from app.services.call_safety import _WORD_NUMBERS, normalise

ACRES_IN_HECTARE = 2.4711
MOST_ACRES = 200
_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_ACRE = r"acres?\b|ఎకర|एकड़|एकड़|ஏக்கர|ಎಕರೆ"
_CENT = r"cents?\b|సెంట|सेंट|சென்ட்|ಸೆಂಟ್"
_HALF = re.compile(rf"(?:\bhalf(?: an?)?|అర|आधा|आधे|அரை|ಅರ್ಧ) ?(?={_ACRE})")
_WORDS = re.compile(r"(?<!\S)(" + "|".join(sorted(map(re.escape, _WORD_NUMBERS), key=len, reverse=True)) + rf")(?= (?:{_ACRE}|{_CENT}))")
_SAID = re.compile(rf"(?<![\d.])({_NUM}) ?(?:({_ACRE})|({_CENT}))")

# "60 kg N/ha", "2.5 to 3 kg per acre". A number glued to others (100:50:50) is not one amount.
_DOSE = re.compile(
    rf"(?<![\d.,:/+x-])({_NUM})(?:\s*(?:-|–|to)\s*({_NUM}))?\s*(kgs?|kilograms?|gms?|grams?|g|ml|lit(?:re|er)s?|lts?|l)\b"
    r"([^\d.;:\n]{0,30}?)\s*(?:/|\bper\b|\bin (?:one|an?)\b|\bfor (?:one|an?)\b)\s*(acre|ac|hectare|ha)\b", re.I)

# "80: 60: 40 kg/ha": nitrogen, phosphorus and potash, always in this order.
_N1 = r"\d{1,3}(?:\.\d+)?(?:\s*[-–]\s*\d{1,3}(?:\.\d+)?)?"
_NPK = re.compile(rf"(?<![\d.:])({_N1})\s*:\s*({_N1})\s*:\s*({_N1})\s*kgs?\b[^\d.;]{{0,30}}?(?:/|\bper\b)\s*(acre|ac|hectare|ha)\b", re.I)
# Kilograms of each fertiliser that hold one kilogram: "2 kg nitrogen (4.4 kg of urea), 1 kg of P2O5 (6.25 kg of SSP)
# and 1 kg of K2O (1.6 kg of MOP)", ANGRAU and the ICAR advisory for Andhra Pradesh.
_IN = (("nitrogen", "urea", 2.2), ("phosphorus", "SSP", 6.25), ("potash", "MOP", 1.6))


def has_npk(text: str) -> bool:
    return bool(_NPK.search(text))


def said(text: str) -> Optional[float]:
    """The land size the farmer just said, in acres. 100 cents are one acre."""
    clean = _HALF.sub("0.5 ", normalise(text))
    clean = _WORDS.sub(lambda m: _WORD_NUMBERS[m[1]], clean)
    found = _SAID.search(clean)
    if not found:
        return None
    acres = float(found[1].replace(",", "")) / (100 if found[3] else 1)
    return acres if 0 < acres <= MOST_ACRES else None


def _down(value: float) -> str:
    step = next((s for limit, s in ((1000, 50), (100, 5), (10, 1), (1, 0.1), (0.1, 0.01)) if value >= limit), 0.001)
    return f"{math.floor(value / step + 1e-9) * step:.3f}".rstrip("0").rstrip(".")


def needed(amount: str, acres: float, per: str = "hectare") -> str:
    """'50-100' for a hectare and 0.5 acres gives '10-20'."""
    share = acres / ACRES_IN_HECTARE if per.lower().startswith("h") else acres
    parts = [_down(float(p.replace(",", "")) * share) for p in amount.split("-")]
    return parts[0] if len(set(parts)) == 1 else "-".join(parts)


def from_guides(texts: List[str], acres: float, most: int = 8) -> List[dict]:
    """Each amount per acre or hectare in these passages, worked out for this land."""
    out, seen = [], set()
    for text in texts:
        for m in _NPK.finditer(text):
            if not re.search(r"\bN\b|NPK|nitrogen|P\s?2?\s?O", text[max(0, m.start() - 120):m.end() + 30]):
                continue
            total = [needed(re.sub(r"\s*[-–]\s*", "-", n), acres, m[4]) for n in m.groups()[:3]]
            made = ["-".join(_down(float(p) * times) for p in n.split("-")) for n, (_, _, times) in zip(total, _IN)]
            after = re.match(r"[^\d;@]*", text[m.end():m.end() + 45])[0]   # "during kharif", and not the next dose
            out.append({"guide_says": f"N : P2O5 : K2O {' '.join((m[0] + after).split())}",
                        "for_this_land": f"for {acres:g} acres, the whole season: " + ", ".join(f"about {n} kg {name}" for n, (name, _, _) in zip(total, _IN))
                                         + ", which is " + ", ".join(f"about {n} kg {name}" for n, (_, name, _) in zip(made, _IN)) + " for the same land"})
        for m in _DOSE.finditer(text):
            low, high, unit, what, per = m.groups()
            if re.search(r"\d\s*[:+–-]\s*$", text[:m.start()]):   # the last part of 80: 60: 40
                continue
            per = "acre" if per.lower().startswith("ac") else "hectare"
            same = re.split(r"[.;\n]\s", text[max(0, m.start() - 60):m.start()])[-1] + m[0]   # only this sentence
            if re.search(r"yield|produc|harvest", same, re.I) or " ".join(m[0].split()) in seen:
                continue
            seen.add(" ".join(m[0].split()))
            total = needed(f"{low}-{high}" if high else low, acres, per)
            before = " ".join(same[:-len(m[0])].split())   # what the amount is of
            out.append({"guide_says": f"{before} {' '.join(m[0].split())}".strip(),
                        "for_this_land": " ".join(f"about {total} {unit}{what.strip('() ') and ' ' + what.strip('() ')} for {acres:g} acres".split())})
    return out[:most]
