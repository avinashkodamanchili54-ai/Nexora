"""Medicines that are allowed in India but have made a buying country refuse the crop.

Short on purpose: only what a named source says. A medicine that is not here is NOT known to be safe for export,
so nothing in the app may say it is. A buyer adds the chemicals it refuses on its own page.
"""
import re
from typing import List, NamedTuple

from app.services import call_safety


class Rule(NamedTuple):
    crop: str       # a crop key
    chemical: str
    market: str     # a key of MARKETS
    source: str


RULES = (
    # Acephate can turn into methamidophos, the residue China found on Indian chilli in June 2026.
    Rule("chilli", "acephate", "china", "https://m.thewire.in/article/economy/now-china-rejects-chilli-from-india-after-rice-ran-into-trouble-in-may"),
    Rule("chilli", "methamidophos", "china", "https://m.thewire.in/article/economy/now-china-rejects-chilli-from-india-after-rice-ran-into-trouble-in-may"),
    # The limit for rice went from 1 to 0.01 mg/kg in 2017. Raising it to 0.09 was proposed in 2023; check before a real pilot.
    Rule("rice", "tricyclazole", "eu", "https://eur-lex.europa.eu/eli/reg/2017/983/oj/eng"),
)
MARKETS = {
    "china": {"en": "China", "te": "చైనా", "hi": "चीन", "ta": "சீனா", "kn": "ಚೀನಾ"},
    "eu": {"en": "Europe", "te": "యూరప్", "hi": "यूरोप", "ta": "ஐரோப்பா", "kn": "ಯುರೋಪ್"},
}


def letters(text: str) -> str:
    """Telugu and Hindi spellings that call_safety knows become English, and everything but letters goes."""
    return re.sub(r"[^a-z]+", " ", call_safety._comparable(text or "").lower()).strip()


def market_for(crop: str, product: str) -> str:
    said = letters(product).split()
    return next((r.market for r in RULES if r.crop == crop and r.chemical in said), "")


def refused_by(product: str, buyers: List[dict]) -> List[str]:
    """Names of the buyers whose own list has this chemical."""
    said = f" {letters(product)} "
    return [b["name"] for b in buyers if any((word := letters(a)) and f" {word} " in said for a in b.get("avoid") or [])]
