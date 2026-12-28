"""Hybrid Medication-Attribute Relation Extraction (NER + Indian Dosage/Frequency/Duration)."""

import re

DOSAGE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|gm|ml|iu|%|tablets?|tabs?|caps?|capsules?)\b", re.IGNORECASE)
FREQ_RE = re.compile(
    r"\b(?:OD|BD|BID|TDS|TID|QID|HS|SOS|PRN|STAT|once daily|twice daily|thrice daily|"
    r"every \d+ hours?|daily|nightly|at bedtime|before food|after food|before breakfast)\b",
    re.IGNORECASE,
)
DURATION_RE = re.compile(r"\b(?:for|x)\s+\d+\s*(?:days?|weeks?|months?)\b", re.IGNORECASE)


def link_medication_relations(entities: list[dict], full_text: str | None = None) -> list[dict]:
    """Attach DOSAGE, FREQUENCY, and DURATION entities (from NER or Indian hybrid patterns)
    to each MEDICATION entity within its local clause window.
    """
    meds = [e for e in entities if e["label"] == "MEDICATION"]
    attrs = [e for e in entities if e["label"] in ("DOSAGE", "FREQUENCY", "DURATION")]

    linked = []
    for i, med in enumerate(meds):
        prev_med_end = meds[i - 1]["end_char"] if i > 0 else 0
        next_med_start = meds[i + 1]["start_char"] if i + 1 < len(meds) else med["end_char"] + 120
        bound = min(next_med_start, med["end_char"] + 120)

        dosage, freq, duration = None, None, None
        for a in attrs:
            if med["end_char"] <= a["start_char"] < bound:
                if a["label"] == "DOSAGE" and dosage is None:
                    dosage = a["text"]
                elif a["label"] == "FREQUENCY" and freq is None:
                    freq = a["text"]
                elif a["label"] == "DURATION" and duration is None:
                    duration = a["text"]

        # Hybrid fallback on local window around medication (handles '400mg ibuprofen' & 'paracetamol 650 mg SOS')
        if full_text:
            win_start = max(prev_med_end, med["start_char"] - 25)
            # Stop at sentence boundary if present before/after
            snippet_pre = full_text[win_start:med["start_char"]]
            snippet_post = full_text[med["end_char"]:bound]
            if "." in snippet_post:
                snippet_post = snippet_post.split(".", 1)[0]
            if "." in snippet_pre:
                snippet_pre = snippet_pre.rsplit(".", 1)[-1]

            if dosage is None:
                m_post = DOSAGE_RE.search(snippet_post)
                m_pre = DOSAGE_RE.search(snippet_pre)
                if m_post:
                    dosage = m_post.group(0).strip()
                elif m_pre:
                    dosage = m_pre.group(0).strip()

            if freq is None:
                m_f = FREQ_RE.search(snippet_post) or FREQ_RE.search(snippet_pre)
                if m_f:
                    freq = m_f.group(0).strip()

            if duration is None:
                m_dur = DURATION_RE.search(snippet_post)
                if m_dur:
                    duration = m_dur.group(0).strip()

        linked.append({
            "name": med["text"],
            "dosage": dosage,
            "frequency": freq,
            "duration": duration,
            "status": med.get("status", "present"),
            "confidence": med["confidence"],
            "start_char": med["start_char"],
            "end_char": med["end_char"],
            "normalized_salt": med.get("normalized_salt"),
            "d3_brand_count": med.get("d3_brand_count"),
        })
    return linked
