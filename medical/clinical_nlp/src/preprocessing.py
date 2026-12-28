"""Clinical Text Preprocessing: cleaning, sentence splitting, and section detection."""

import re
from dataclasses import dataclass

SECTION_HEADERS = (
    "chief complaint",
    "history of present illness",
    "past medical history",
    "medications",
    "discharge medications",
    "allergies",
    "diagnosis",
    "discharge diagnosis",
    "assessment",
    "plan",
    "investigations",
    "labs",
    "procedures",
)


@dataclass
class SentenceSpan:
    text: str
    start_char: int
    end_char: int
    section: str


def clean_clinical_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def split_sentences_with_sections(text: str) -> list[SentenceSpan]:
    """Split clinical note into sentences while tracking the active clinical section."""
    cleaned = clean_clinical_text(text)
    current_section = "general"
    spans: list[SentenceSpan] = []

    offset = 0
    for line in cleaned.split("\n"):
        stripped = line.strip()
        if not stripped:
            offset += len(line) + 1
            continue

        lower_no_colon = stripped.rstrip(":").lower().strip()
        if lower_no_colon in SECTION_HEADERS or (
            stripped.endswith(":") and len(stripped) < 40 and any(h in lower_no_colon for h in SECTION_HEADERS)
        ):
            current_section = lower_no_colon
            offset += len(line) + 1
            continue

        # Split line into sentences preserving exact character offsets
        for m in re.finditer(r"[^.!?\n]+[.!?]?", line):
            seg = m.group(0).strip()
            if not seg:
                continue
            s_idx = offset + line.find(seg, m.start())
            e_idx = s_idx + len(seg)
            spans.append(SentenceSpan(text=seg, start_char=s_idx, end_char=e_idx, section=current_section))

        offset += len(line) + 1

    return spans
