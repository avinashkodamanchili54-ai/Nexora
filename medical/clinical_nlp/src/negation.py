"""Clinical Negation & Assertion Detection (NegEx-style + Section-Aware)."""

import re

NEGATION_CUES = (
    r"\bno\b", r"\bnot\b", r"\bdenies\b", r"\bdenied\b", r"\bnegative for\b",
    r"\bwithout\b", r"\bruled out\b", r"\bno history of\b", r"\babsent\b",
)
UNCERTAIN_CUES = (
    r"\bpossible\b", r"\bprobable\b", r"\bsuspected\b", r"\bquestionable\b",
    r"\bmay have\b", r"\brule out\b", r"\blikely\b",
)
HISTORICAL_CUES = (
    r"\bhistory of\b", r"\bpast medical history\b", r"\bprevious\b", r"\bprior\b",
)


def detect_assertion(sentence_text: str, entity_start_in_sent: int, section: str = "general") -> str:
    """Return one of: 'present', 'absent', 'uncertain', 'historical'."""
    window = sentence_text[max(0, entity_start_in_sent - 45):entity_start_in_sent].lower()

    for pat in NEGATION_CUES:
        if re.search(pat, window):
            return "absent"
    for pat in UNCERTAIN_CUES:
        if re.search(pat, window):
            return "uncertain"
    for pat in HISTORICAL_CUES:
        if re.search(pat, window) or "past medical history" in section.lower():
            return "historical"
    return "present"
