"""Build the document knowledge base from the PDFs in `ragsource/`.

    cd backend && ../.venv/bin/python -m scripts.build_knowledge_base

Run it again after adding, changing or removing a file: only new and changed passages are embedded. The running app
picks up the change by itself. A new PDF needs an entry in ragsource/sources.json, see docs/KNOWLEDGE_BASE.md.

Four kinds of document, four chunkers:
  register  CIB&RC pesticide tables   one table row = one record, product name repeated on each
  manual    Training modules, organic package of practices   split at headings, recipes stay whole
  state     State crop guides: split at crop headings, so every passage knows its crop and its state
  report    ICAR annual report, two columns   split at the bold crop name that starts a paragraph

The call-centre (KCC) answers from kcc_rag.db join them in the same database as their own collection.

Output: local_data/knowledge.db (not in git), one SQLite file, see app/services/knowledge_store.py.
  chunks          everything that can be searched, with collection = register, guide, state_guide, report or kcc
  vectors         the vector index (sqlite-vec)
  pesticide_uses  the register rows as columns, for exact lookup of a dose by crop and pest
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.knowledge_terms import _CROP_RE, crop_keys, pest_keys, restricted_in, useless_call  # noqa: E402

SOURCE_DIR = BACKEND_DIR.parent / "ragsource"
DATA_DIR = BACKEND_DIR / "local_data"
CACHE_DIR = DATA_DIR / "knowledge_cache"
EXTRACT_VERSION = 2
MAX_WORDS = 220  # about 320 tokens of English; the model reads at most 512
MIN_WORDS = 12


@dataclass(frozen=True)
class Source:
    pattern: str
    kind: str
    title: str
    category: str = ""
    first_page: int = 2
    last_page: int = 10_000
    state: str = ""  # for a guide written for one state
    subjects: str = ""  # headings that end the current crop, where the guide's own numbering shows it
    chapters: tuple = ()  # ((first page, state), ...) for a guide with one chapter per state


_KHARIF = ((17, "Andaman & Nicobar Islands"), (21, "Andhra Pradesh"), (35, "Arunachal Pradesh"), (40, "Assam"), (48, "Bihar"), (55, "Chhattisgarh"),
           (62, "Goa"), (65, "Gujarat"), (77, "Haryana, Delhi"), (84, "Himachal Pradesh"), (99, "Jammu & Kashmir"), (120, "Jharkhand"), (126, "Karnataka"),
           (136, "Kerala"), (141, "Ladakh"), (147, "Lakshadweep"), (149, "Madhya Pradesh"), (155, "Maharashtra"), (178, "Manipur"), (184, "Meghalaya"),
           (188, "Mizoram"), (194, "Nagaland"), (203, "Odisha"), (207, "Punjab"), (225, "Rajasthan"), (249, "Sikkim"), (253, "Tamil Nadu, Puducherry"),
           (259, "Telangana"), (266, "Tripura"), (269, "Uttar Pradesh"), (280, "Uttarakhand"), (296, "West Bengal"))
_RABI = ((25, "Himachal Pradesh"), (36, "Punjab"), (55, "Jammu & Kashmir"), (78, "Ladakh"), (84, "Uttarakhand"), (94, "Rajasthan"), (126, "Haryana, Delhi"),
         (139, "Uttar Pradesh"), (182, "Bihar"), (199, "Jharkhand"), (215, "West Bengal"), (224, "Odisha"), (234, "Andaman & Nicobar Islands"), (243, "Assam"),
         (250, "Sikkim"), (256, "Arunachal Pradesh"), (267, "Manipur"), (278, "Meghalaya"), (288, "Mizoram"), (300, "Nagaland"), (306, "Tripura"),
         (315, "Maharashtra"), (326, "Gujarat"), (331, "Madhya Pradesh"), (342, "Chhattisgarh"), (358, "Andhra Pradesh"), (375, "Telangana"),
         (388, "Tamil Nadu, Puducherry"), (404, "Karnataka"), (422, "Kerala"), (433, "Lakshadweep"))


SOURCES = [
    Source("Fungicide MUP*.pdf", "register", "CIB&RC approved uses: Fungicides (30.09.2026)", "fungicide"),
    Source("MUP (insecticide)*.pdf", "register", "CIB&RC approved uses: Insecticides (30.09.2026)", "insecticide"),
    Source("4. Herbicides MUP*.pdf", "register", "CIB&RC approved uses: Herbicides (30.09.2026)", "herbicide"),
    Source("5. PGR MUP*.pdf", "register", "CIB&RC approved uses: Plant growth regulators (30.09.2026)", "growth regulator"),
    Source("3. bio fungicides MUP*.pdf", "register", "CIB&RC approved uses: Bio-fungicides (30.09.2026)", "bio-fungicide"),
    Source("MUP (bio insecticide)*.pdf", "register", "CIB&RC approved uses: Bio-insecticides (30.09.2026)", "bio-insecticide"),
    # Before the two-day module, which repeats much of it: the first copy of a text is the one kept.
    Source("05-Dyas-Training-Module*.pdf", "manual", "NCONF Natural Farming: five-day module for Krishi Sakhis (2023)", first_page=3),
    Source("02-Days-Master-Trainer*.pdf", "manual", "NCONF Natural Farming: two-day module for master trainers (2023)", first_page=3),
    Source("Horticulture_Crop*.pdf", "manual", "NCONF Organic Package of Practices: Horticultural Crops (2022)", first_page=5),
    # Newest first: where two guides of a state share a text, the first copy is kept.
    Source("state_guides/ICAR_Kharif_Advisory_2025*.pdf", "state", "ICAR Kharif Agro-Advisories for Farmers (2025)", first_page=17, last_page=307, chapters=_KHARIF),
    # After page 438 the same advice follows in regional languages, as drawings that hold no text.
    Source("state_guides/ICAR_Rabi_Advisory_2021*.pdf", "state", "ICAR Rabi Agro-Advisory for Farmers (2021-22)", first_page=25, last_page=438, chapters=_RABI),
    Source("state_guides/PAU_Punjab_Kharif.pdf", "state", "PAU Package of Practices, Punjab: Kharif (2026)", first_page=9, state="Punjab"),
    Source("state_guides/PAU_Punjab_Rabi.pdf", "state", "PAU Package of Practices, Punjab: Rabi (2025-26)", first_page=9, state="Punjab"),
    Source("state_guides/PAU_Punjab_Vegetables.pdf", "state", "PAU Package of Practices, Punjab: Vegetables (2021)", first_page=9, state="Punjab"),
    Source("state_guides/TNAU_TamilNadu_Agriculture_2020.pdf", "state", "TNAU Crop Production Guide, Tamil Nadu: Agriculture (2020)", first_page=11, state="Tamil Nadu, Puducherry"),
    Source("state_guides/TNAU_TamilNadu_Horticulture_2020.pdf", "state", "TNAU Crop Production Guide, Tamil Nadu: Horticulture (2020)", first_page=15, state="Tamil Nadu, Puducherry"),
    Source("state_guides/ANGRAU_AP_SouthernZone*.pdf", "state", "ANGRAU Recommendations, Andhra Pradesh Southern Zone (2016-17)", first_page=3, subjects=r"^[XVI]+\.? +[A-Z ]{5,}$", state="Andhra Pradesh"),
    Source("state_guides/APCNF_AP_NaturalFarming.pdf", "state", "APCNF Best Practices for Natural Farming, Andhra Pradesh", first_page=5, last_page=168, state="Andhra Pradesh"),
    Source("state_guides/CRIDA_AP_Guntur*.pdf", "state", "ICAR-CRIDA Contingency Plan, Guntur district, Andhra Pradesh", first_page=8, state="Andhra Pradesh"),
    Source("state_guides/AAU_Assam_Rabi.pdf", "state", "AAU Package of Practices, Assam: Rabi (2009)", first_page=5, state="Assam"),
    Source("state_guides/AAU_Assam_Horticulture.pdf", "state", "AAU Package of Practices, Assam: Horticulture and Fisheries (2010)", first_page=11, state="Assam"),
    Source("Crop_Management.pdf", "report", "ICAR Annual Report 2007-08: Crop Management", first_page=1),
]


# --- Reading the PDF ---------------------------------------------------------

_BULLET = re.compile(r"^[\s•➢✓●▪○❖\-–\uf000-\uf0ff]+")


def _read_pages(job) -> List[dict]:
    path, pages = job
    import pymupdf

    out = []
    with pymupdf.open(path) as doc:
        for number in pages:
            page = doc[number]
            found = page.find_tables().tables
            boxes = [pymupdf.Rect(t.bbox) for t in found]
            rules = _horizontal_rules(page) if found else []
            lines, bold_lines = [], []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(s["text"] for s in line["spans"])
                    if not text.strip():
                        continue
                    box = pymupdf.Rect(line["bbox"])
                    centre = (box.tl + box.br) / 2
                    words = [s for s in line["spans"] if _BULLET.sub("", s["text"]).strip()]
                    bold = [bool(s["flags"] & 16 or "Bold" in s["font"]) for s in words]
                    if bold and all(bold):
                        bold_lines.append({"text": text.strip(), "top": box.y0, "bottom": box.y1})
                    if any(b.contains(centre) for b in boxes):
                        continue
                    lead = ""
                    for span, is_bold in zip(words, bold):
                        if not is_bold:
                            break
                        lead += span["text"]
                    lines.append({
                        "text": text.strip(), "x": box.x0, "y": box.y0 / page.rect.height,
                        "size": round(max((s["size"] for s in words), default=0), 1),
                        "bold": bool(bold) and all(bold), "lead": lead.strip(),
                    })
            out.append({
                "page": number + 1, "lines": lines, "bold": sorted(bold_lines, key=lambda b: b["top"]),
                "tables": [{
                    "y": b.y0 / page.rect.height, "rows": t.extract(),
                    "row_y": [[row.bbox[1], row.bbox[3]] for row in t.rows],
                    "ruled": [_is_ruled(rules, row.bbox[1], b) for row in t.rows],
                } for b, t in zip(boxes, found)],
            })
    return out


def _horizontal_rules(page) -> List[tuple]:
    """Drawn lines only. The white boxes behind highlighted text are not lines, though they look like row edges."""
    rules = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l" and abs(item[1].y - item[2].y) < 1:
                rules.append((item[1].y, min(item[1].x, item[2].x), max(item[1].x, item[2].x)))
            elif item[0] == "re" and item[1].height < 2:
                rules.append((item[1].y0, item[1].x0, item[1].x1))
    return rules


def _is_ruled(rules: List[tuple], y: float, box) -> bool:
    covered = sum(min(x1, box.x1) - max(x0, box.x0) for ry, x0, x1 in rules if abs(ry - y) < 2.5 and x1 > box.x0 and x0 < box.x1)
    return covered > 0.12 * box.width


def read_pdf(path: Path, first_page: int, workers: int, last_page: int = 10_000) -> List[dict]:
    """Table detection is slow, so pages are read in parallel and the result is cached by file content."""
    digest = file_digest(path)
    cache = CACHE_DIR / f"{digest[:16]}-v{EXTRACT_VERSION}.json"
    if cache.exists():
        pages = json.loads(cache.read_text())
    else:
        import pymupdf

        with pymupdf.open(path) as doc:
            numbers = list(range(len(doc)))
        jobs = [(str(path), numbers[i : i + 8]) for i in range(0, len(numbers), 8)]
        with ProcessPoolExecutor(workers) as pool:
            pages = [page for part in pool.map(_read_pages, jobs) for page in part]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(pages, ensure_ascii=False))
    return [p for p in pages if first_page <= p["page"] <= last_page]


def find_pdf(source: Source, source_dir: Path) -> Path:
    """The large manuals are left out of the Kaggle bundle. Their saved pages are used instead."""
    matches = sorted(source_dir.glob(source.pattern)) or [
        source_dir / name for name in _saved_digests() if Path(name).match(Path(source.pattern).name)]
    if len(matches) != 1:
        raise SystemExit(f"Expected one file for {source.pattern!r} in {source_dir}, found {len(matches)}")
    return matches[0]


def _saved_digests() -> Dict[str, str]:
    listing = CACHE_DIR / "files.json"
    return json.loads(listing.read_text()) if listing.exists() else {}


def file_digest(path: Path) -> str:
    if not path.exists():
        return _saved_digests()[path.name]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tidy(text: Optional[str]) -> str:
    text = (text or "").replace("ϐ", "f").replace("Ƙƌ", "th")  # broken letters in the ICAR Kharif guide
    text = re.sub(r"[\uf000-\uf0ff\u200b\ufffd]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# --- Pesticide registers -----------------------------------------------------

FIELDS = ("crop", "target", "ai_dose", "product_dose", "water", "waiting_days")
_HEADER = re.compile(
    r"name of|common name|dosage|dose/ha|^a\.? ?i\b|formulati|dilution|waiting|weed species|approved crops"
    r"|time of application|^crop$|agricultural use|major uses|formulations use|combination uses", re.I)
_STRENGTH = re.compile(r"\d\s*%|\d\s*(?:EC|SC|WP|WG|SL|SG|SP|GR|DF|FS|ppm)\b|cfu|w/w|w/v|accession|strain|potency", re.I)
_PRODUCT = re.compile(r"^[A-Z][A-Za-z,\-]+ ?.*\d\s*(?:%|g/l).*\b(EC|SC|WP|WG|WDG|SL|SG|SP|GR?|DF|FS|WS|DS|EW|ME|SE|OD|CS|DC|ZC|WSG|WSP|AS|LF|CG|RB|Tablet|Paste|Gel)\b", re.S)
_PRODUCT_LINE = re.compile(r"[A-Za-z]{4}.*\d\s*(?:%|g/l)|\d\s*%.*[A-Za-z]{4}")
_NEW_INSTRUCTION = re.compile(r"^(treat|apply|spray|mix|soak|drench|dip)\b", re.I)


def register_records(pages: List[dict], category: str) -> List[dict]:
    """One record per approved use. A row whose columns cannot be matched for certain has reliable=False,
    and its doses are never shown: a dose in the wrong column is worse than no dose."""
    records: List[dict] = []
    product = ""
    last_y = 0.0
    prefix = ""  # start of an instruction that the table split away from its crop row

    for page in pages:
        headers = _bold_products(page["bold"])
        last_y = 0.0
        for table in sorted(page["tables"], key=lambda t: t["y"]):
            rows, tops = _whole_rows(table)
            layouts = _layouts(rows)
            for row, top in zip(rows, tops):
                for y, name in headers:  # the last bold product name above this row, inside the table or not
                    if last_y < y <= top:
                        product, prefix = name, ""
                last_y = max(last_y, top)
                filled = [(i, c) for i, c in enumerate(row) if c is not None]
                texts = [c for _, c in filled if c]
                joined = " ".join(texts)
                if any(abs(y - top) < 25 and _same(joined, name) for y, name in headers):
                    product, prefix = next(n for y, n in headers if abs(y - top) < 25 and _same(joined, n)), ""
                    last_y = max(last_y, top + 1)
                    continue
                if not texts:
                    continue
                is_product = len(texts) == 1 and _PRODUCT.match(texts[0]) and "@" not in texts[0] and len(texts[0].split()) < 45
                if is_product or (len(texts) == 1 and row[0] and (len(filled) == 1 or _STRENGTH.search(texts[0]))):
                    if not _HEADER.search(texts[0]) or _STRENGTH.search(texts[0]):
                        product, prefix = texts[0], ""
                    continue
                if sum(bool(_HEADER.search(t)) for t in texts) >= 2:
                    continue
                last = records[-1] if records and records[-1]["product"] == product else None

                if len(row) == 3 and len(filled) == 3:
                    crop, target, how = row
                    if not crop:
                        starts_new = _NEW_INSTRUCTION.match(how) and not target
                        if starts_new or last is None:
                            prefix = tidy(f"{prefix} {how}")
                        else:
                            last["target"] = tidy(f"{last['target']} {target}")
                            last["instructions"] = tidy(f"{last['instructions']} {how}")
                        continue
                    records.append(_record(category, product, page["page"], crop=crop, target=target,
                                           instructions=tidy(f"{prefix} {how}")))
                    prefix = ""
                    continue

                values = _place(row, filled, layouts)
                if values is None:
                    if len(filled) == 2 and row[0]:  # household and public health products
                        records.append(_record(category, product, page["page"], target=row[0], instructions=filled[1][1]))
                    elif row[0] or last is None:
                        records.append(_record(category, product, page["page"], crop=row[0] or "",
                                               instructions=" | ".join(texts), reliable=False))
                    elif layouts and max(i for i, c in filled if c) < min(x[2] for x in layouts) and not re.search(r"\d", "".join(texts)):
                        last["target"] = tidy(f"{last['target']} {' '.join(texts)}")  # rest of a wrapped pest name
                    else:  # an unplaced fragment makes the row above uncertain too
                        last["instructions"] = tidy(f"{last['instructions']} {' '.join(texts)}")
                        last["reliable"] = False
                    continue

                if last and not values["crop"]:
                    has_dose = values["product_dose"] and (values["water"] or values["waiting_days"])
                    if not has_dose and values["crop"] is not None:  # the row above, carried over a page break
                        for name in FIELDS:
                            last[name] = tidy(f"{last[name]} {values[name] or ''}")
                        continue
                # None is a cell merged with the one above it, so it has that value.
                blank_crop = values["crop"] == ""
                for name in FIELDS:
                    if values[name] is None or (blank_crop and name in ("crop", "target") and not values[name]):
                        values[name] = last[name] if last else ""
                records.append(_record(category, product, page["page"], **values))

        for y, name in headers:  # a product name at the foot of the page, with its rows on the next
            if y > last_y:
                product, prefix = name, ""

    for record in records:
        if not record["product"] or not _plausible(record):
            record["reliable"] = False
    return records


def _same(cell: str, name: str) -> bool:
    a, b = (re.sub(r"\W", "", t).lower() for t in (cell, name))
    return len(a) > 5 and (a == b or (len(a) > 0.6 * len(b) and a in b) or (len(b) > 0.6 * len(a) and b in a))


def _bold_products(bold: List[dict]) -> List[tuple]:
    """(y, name) of each product heading. A long name can run over several bold lines."""
    groups: List[list] = []
    for line in bold:
        if groups and -3 <= line["top"] - groups[-1][-1]["bottom"] < 4 and not _PRODUCT_LINE.search(line["text"]):
            groups[-1].append(line)
        elif _PRODUCT_LINE.search(line["text"]) and not _HEADER.search(line["text"]):
            groups.append([line])
    return [(g[0]["top"], tidy(" ".join(ln["text"] for ln in g))) for g in groups]


def _whole_rows(table: dict) -> tuple:
    """Join rows that have no drawn line between them: they are one row, cut up by text highlights."""
    rows, tops = [], []
    trust_rules = sum(table["ruled"]) >= 2
    for row, (top, _), ruled in zip(table["rows"], table["row_y"], table["ruled"]):
        cells = [None if c is None else tidy(c) for c in row]
        if rows and trust_rules and not ruled:
            rows[-1] = [b if a is None else a if b is None else tidy(f"{a} {b}") for a, b in zip(rows[-1], cells)]
        else:
            rows.append(cells)
            tops.append(top)
    return rows, tops


def _layouts(rows: List[list]) -> List[tuple]:
    """Which table columns hold the six real ones. Extra columns appear where cell borders do not line up."""
    found = set()
    for row in rows:
        filled = [i for i, c in enumerate(row) if c is not None]
        empty = [i for i in filled[1:] if not row[i]]
        if len(filled) == 7 and len(empty) == 1:
            filled.remove(empty[0])
        if len(filled) == 6:
            found.add(tuple(filled))
    return sorted(found)


def _plausible(record: dict) -> bool:
    """Words in a number column mean the text ran across columns."""
    for name in ("ai_dose", "product_dose"):
        if record[name].endswith(("-", "–")) and _has(record[name]):  # a range cut in half
            return False
        if _has(record[name]) and not re.search(r"\d", record[name]) or len(record[name].split()) > 25:
            return False
    waiting = record["waiting_days"]
    return not _has(waiting) or bool(re.search(r"\d|nil|not |^n\.?a|harvest|applicable|required", waiting, re.I))


def _record(category: str, product: str, page: int, reliable: bool = True, instructions: str = "", **values) -> dict:
    return {"category": category, "product": product, "page": page, "reliable": reliable,
            "instructions": instructions, **{name: values.get(name) or "" for name in FIELDS}}


def _place(row: list, filled: list, layouts: list) -> Optional[Dict[str, Optional[str]]]:
    """Match cells to the six columns. Returns None when more than one reading is possible."""
    if len(filled) == 6:
        return dict(zip(FIELDS, (c for _, c in filled)))
    written = [c for _, c in filled if c]
    if len(written) == 6 and row[0]:  # all six columns have text, so any other cell is an empty sliver
        return dict(zip(FIELDS, written))
    if len(filled) == 7:  # an empty sliver between two real columns
        empty = [i for i, c in filled[1:] if not c]
        if len(empty) == 1:
            return dict(zip(FIELDS, (c for i, c in filled if i != empty[0])))
        return None
    used = {i for i, _ in filled}
    readings = {tuple(row[i] for i in layout) for layout in layouts if used <= set(layout)}
    return dict(zip(FIELDS, readings.pop())) if len(readings) == 1 and len(filled) >= 3 else None


def _has(value: str) -> bool:
    return bool(value.strip(" -–—*."))


def register_chunk(source: Source, r: dict) -> Optional[dict]:
    crops = crop_keys(r["crop"])
    where = r["crop"] or "household or public health use"
    parts = [f"{source.category.capitalize()} {r['product']} is approved on {where}"]
    if _has(r["target"]):
        parts[0] += f" for {r['target']}"
    if r["reliable"]:
        if _has(r["product_dose"]):
            parts.append(f"Product dose as printed (g or ml per hectare unless stated): {r['product_dose']}")
        if _has(r["ai_dose"]):
            parts.append(f"Active ingredient as printed (g per hectare unless stated): {r['ai_dose']}")
        if _has(r["water"]):
            parts.append(f"Water (litres per hectare unless stated) or method: {r['water']}")
        if _has(r["waiting_days"]):
            parts.append(f"Waiting period before harvest: {r['waiting_days']} days".replace("days days", "days"))
        if r["instructions"]:
            parts.append(r["instructions"])
    else:
        parts.append("The dose could not be read with certainty. See the source page.")
    if not r["product"] or not r["crop"]:
        crops = []
    return {
        "collection": "register", "section": r["product"], "crops": crops, "page_start": r["page"], "page_end": r["page"],
        "text": ". ".join(parts),
        # Doses are the same few numbers everywhere and only blur the vector, so they are not embedded.
        "embed": f"{source.category} for {r['crop']}: {r['target']}. {r['product']}",
    }


# --- Manuals and reports -----------------------------------------------------

_NOT_HEADING = re.compile(r"^(source|scientifically validated|table|fig|note|s\.? ?no|\d+$|\*+$|https?:)", re.I)
# Labels inside a recipe or a pest entry. They stay in the text, so the recipe is not cut from its name.
_LABEL = re.compile(r"^(ingredients?|method(ology)?|materials?( required)?|preparation|procedure|how to use|uses?|application|dosage"
                    r"|management|control( measures?)?|symptoms?|damage|nature of damage|preventive measures|precautions?|benefits)\b[^a-z]*$", re.I)
_FURNITURE = re.compile(r"^(DARE/ICAR Annual Report.*|Crop Management)$|^\d+\s*(\|\s*P\s*a\s*g\s*e)?$|^National Centre for Organic and Natural Fa?r?ming$|^ICAR (RABI|Kharif) Agro-?Advisory.*$|^\*+$|^❑$", re.I)


# --- State guides: which crop a page is about ----------------------------------

_FARM_WORK = re.compile(
    r"propping|plough|infection|econom|maintenance|manage|cultivat|practi|variet|season|sowing|seed|nurser|plant(ing|ation|s)?\b(?! crops)|irrigat|water|fertili|manur|nutri|weed|pest|disease|insect|harvest|yield|storage|protect"
    r"|improve|introduc|soil|land|climat|spacing|method|control|treatment|prepar|rotation|cropping|operation|production|duration|schedule|application|care|market|processing"
    r"|symptom|damage|after|inter|prun|train|propagat|flower(ing)|ripen|thinning|general|important|recommend|note|hints|area|source|stage|zone|region|table|appendix|annex|condition"
    r"|physiolog|deficien|growth|botan|uses?\b|technolog|types?\b|integrated|biolog|chemical|cultural|spray|precaution|scientific|names?\b|nipping|earthing|gap|forming|dressing|\bfield\b|distribut|merits|ablation|saving|problem|imrov|measure|making|particular|\bbeds?\b|alternativ|\bcrops?\b|layout|appendi|select|package|\bpart\b|zone|acid\b|former|deliver|parent|maintain|isolat|rogu|grading|drying|packing|stor|digging|raising|filling|topping|mulch|dilut|table|content|male|female|line|install|equipment|bio|advis|special|other|list|total|result|benefit|advantage|principle|objective|component|criteria|strateg|situation|system|test|index|status|size|depth|foliar|liquid|solid|organic|inorganic|basal|bor(on|ic)|zinc|iron|sulph|lime\b|gypsum|compost|weather|rain|model|layer|chick|egg|housing|feed|breed|vaccin|\bfirst\b|\bsecond\b|day|month|week|major|minor|quality|dose|time|rate|post|pre\b", re.I)
_CATEGORY = re.compile(
    r"^((major|minor|other|important|rabi|kharif|summer|zaid|winter|field|agricultural|temperate|tropical|sub ?tropical|general|root|leafy|cole|rainy season) )*"
    r"(cereals?|pulses?|oil ?seeds?|commercial|cash|vegetables?|fruits?|horticultur\w*|fodders?|forages?|spices?|plantation|flowers?|floricultur\w*|livestock|live stock|animals?|dairy|cattle|buffalo\w*"
    r"|cows?|poultry|fisher\w*|fish|goats?|goatery|sheep|pigs?|piggery|duck\w*|bees?|bee ?keeping|apicultur\w*|mushrooms?|sericultur\w*|silkworms?|millets?|small millets|medicinal|aromatic|agro ?forestry|agriculture)"
    r"([ ,&/]+(and|crops?|husbandry|plants?|farming|keeping|cultivation|management|production|sector|science|advisor\w*|cum|resources|livestock|dairy|poultry|fisher\w*|goats?|sheep|pigs?|millets?|aromatic|spices?"
    r"|fruits?|vegetables?|flowers?|pulses?|oil ?seeds?|condiments|plantation|bird|birds|rearing|culture|cattle|buffalo\w*|feed|health|care|fodder|horticultur\w*))*$", re.I)
_CROP_EXTRA = re.compile(r"\b(crops?|hybrid|composite|kharif|rabi|summer|winter|spring|autumn|zaid|boro|ahu|sali|bao|early|late|irrigated|rainfed|transplanted|direct|seeded|desi|kabuli|american|sweet|baby|pop"
                         r"|upland|lowland|wet|dry|dryland|cultivation|production|technology|of|and|in|the|for|under|package|practices?|natural|farming|oilseed|vegetable|garden|field|bt|basmati|main|ratoon|toria|raya)\b", re.I)


def _topic(line: dict, body_size: float, subjects: str = "") -> Optional[str]:
    """The crop or subject that a heading starts, or None when the heading is only a step in growing the current crop."""
    text = tidy(_BULLET.sub("", line["text"])).rstrip(":-. ")
    if not line["bold"] or len(text.split()) > 9 or _NOT_HEADING.match(text) or not re.search(r"[A-Za-z]{3}", text):
        return None
    plain = tidy(re.sub(r"^\W*(\(?([ivxIVX]+|\d+(\.\d+)*|[A-Za-z])[.)]\s*)+|\([^)]*\)?", " ", text)).rstrip(":-. ")
    if not plain[:1].isupper() or re.search(r"\w (–|-|\+) ?\w|disclaimer|\bsystem\b", plain, re.I):
        return None  # the end of a wrapped line, or a crop rotation
    if _CATEGORY.match(plain) or (subjects and re.match(subjects, text)):
        return plain
    crops = crop_keys(plain)
    if crops:
        rest = plain
        for key in crops:
            rest = _CROP_RE[key].sub(" ", rest)
        if not re.search(r"[A-Za-z]{3}", _CROP_EXTRA.sub(" ", rest)):
            return plain
    if re.search(r"\([A-Z][a-z]+ +(x )?([a-z]{3,}|spp?)", text) and not _FARM_WORK.search(plain):  # a botanical name
        # Pests have Latin names too, but a guide names its crops in larger or capital letters.
        return plain if plain.isupper() or line["size"] >= body_size + 1 else None
    if plain.isupper() and len(plain) > 3 and re.search("[AEIOU]", plain) and not plain.startswith(("AND ", "OF ")) and len(plain.split()) <= 4 and line["size"] >= body_size and not _FARM_WORK.search(plain) and not pest_keys(plain):
        return plain
    return None


def _state_on(page: int, source: Source) -> str:
    return next((state for first, state in reversed(source.chapters) if first <= page), source.state)


def _repeated_lines(pages: List[dict]) -> set:
    """Running headers and footers: the same words near the edge of many pages."""
    counts = Counter(t for p in pages for t in {tidy(ln["text"]) for ln in p["lines"] if not 0.06 < ln["y"] < 0.93})
    return {t for t, n in counts.items() if n >= max(3, len(pages) // 10)}


def _heading_level(line: dict, body_size: float) -> int:
    text = tidy(_BULLET.sub("", line["text"]))
    if not line["bold"] or _LABEL.match(text) or not re.search(r"[A-Za-z]{3}", text) or len(text.split()) > 14 or _NOT_HEADING.match(text):
        return 0
    return 1 if line["size"] >= body_size + 1.5 else 2


def _is_run_in(line: dict) -> bool:
    lead = line["lead"]
    return not line["bold"] and 3 < len(lead) < 60 and lead[0].isupper() and lead.endswith(":")


def prose_chunks(pages: List[dict], source: Source) -> List[dict]:
    repeated = _repeated_lines(pages)
    sizes = Counter(ln["size"] for p in pages for ln in p["lines"] if not ln["bold"])
    body_size = sizes.most_common(1)[0][0]
    topic, chapter, section, state = "", "", "", source.state
    chunks: List[dict] = []
    buffer: List[tuple] = []  # (page, text)
    after_heading = 0  # level of the heading just read, while no text has followed it

    def flush() -> None:
        nonlocal buffer
        if re.match(r"references?$|index$", section or chapter, re.I) or _is_broken_table(buffer):
            buffer = []
        for part in _pack(buffer):
            chunks.append(_prose_chunk(source, chapter, section, part, topic, state))
        buffer = []

    for page in pages:
        if source.kind == "state" and (now := _state_on(page["page"], source)) != state:
            flush()
            topic, chapter, section, state = "", "", "", now
        items = [("line", ln["y"], ln) for ln in page["lines"]] + [("table", t["y"], t) for t in page["tables"]]
        if source.kind != "report":  # the report is in two columns, already stored in reading order
            items.sort(key=lambda item: item[1])
        for kind, _, item in items:
            if kind == "table":
                rows = [[tidy(c) if c is not None else None for c in row] for row in item["rows"]]
                if sum(any(c for c in row) for row in rows) >= 2:
                    caption = buffer[-1][1] if buffer and buffer[-1][1].lower().startswith("table") else ""
                    for text in table_texts(rows):
                        chunks.append(_prose_chunk(source, chapter, section, [(page["page"], tidy(f"{caption}\n") + "\n" + text)], topic, state))
                continue
            text = tidy(item["text"])
            if not text or text in repeated or _FURNITURE.match(text):
                continue
            if source.kind == "state" and (found := _topic(item, body_size, source.subjects)):
                flush()
                topic, chapter, section, after_heading = found, "", "", 0
                continue
            level = _heading_level(item, body_size)
            if level:
                flush()
                name = tidy(_BULLET.sub("", text)).rstrip(":")
                if level == after_heading and len(name.split()) < 8:  # a heading wrapped over two lines
                    name = f"{chapter if level == 1 else section} {name}"
                if level == 1:
                    chapter, section = name, ""
                else:
                    section = name
                after_heading = level
                continue
            after_heading = 0
            if source.kind != "manual" and _is_run_in(item) and (source.kind == "report" or sum(len(t.split()) for _, t in buffer) > 60):
                flush()
                section = item["lead"].rstrip(":")
            buffer.append((page["page"], text))
    flush()
    return [c for c in chunks if len(c["text"].split()) >= MIN_WORDS and not (source.kind == "state" and _is_loose_cells(c["text"]))]


def _is_loose_cells(text: str) -> bool:
    """Numbers without their row and column names, or a list of phone numbers."""
    words = text.split()
    real = sum(bool(re.match(r"\W*[A-Za-z]{3,}", w)) for w in words)
    return real < 8 or real < 0.35 * len(words) or len(re.findall(r"\b\d{6,11}\b|@\w+\.", text)) >= 2


def _is_broken_table(lines: List[tuple]) -> bool:
    """A table without ruled lines comes out as loose cells, which would be read against the wrong column."""
    lengths = sorted(len(t.split()) for _, t in lines)
    return len(lengths) > 8 and lengths[len(lengths) // 2] <= 2


def _pack(lines: List[tuple]) -> List[List[tuple]]:
    """Fill chunks up to MAX_WORDS, cutting at a line that ends a sentence or list item when one is near."""
    parts, current, count = [], [], 0
    for index, (page, text) in enumerate(lines):
        current.append((page, text))
        count += len(text.split())
        following = lines[index + 1][1] if index + 1 < len(lines) else ""
        good_end = text.endswith((".", "!", "?", ":")) or bool(_BULLET.match(following)) or following[:2].rstrip(".").isdigit()
        if count >= MAX_WORDS * 1.25 or (count >= MAX_WORDS * 0.85 and good_end):
            parts.append(current)
            current = current[-1:] if len(current[-1][1].split()) < 30 else []  # one line of overlap
            count = sum(len(t.split()) for _, t in current)
    if current and (not parts or count > MIN_WORDS):
        parts.append(current)
    return parts


def table_texts(rows: List[list]) -> List[str]:
    """Rows as 'Column: value' text so that every row still makes sense when the table is split."""
    width = max(len(r) for r in rows)
    header = [c or "" for c in rows[0]] + [""] * (width - len(rows[0]))
    labelled = sum(bool(h) for h in header) >= 2 and max(len(h.split()) for h in header) <= 8
    above: List[str] = [""] * width
    texts, current, count = [], [], 0
    for row in rows[1:] if labelled else rows:
        cells = []
        for i, cell in enumerate(row):
            if cell:
                above[i] = cell
            elif i == 0:
                cell = above[0]
            if cell:
                cells.append(f"{header[i]}: {cell}" if labelled and header[i] else cell)
        if not cells:
            continue
        line = "; ".join(cells)
        words = len(line.split())
        if current and count + words > MAX_WORDS:
            texts.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += words
    if current:
        texts.append("\n".join(current))
    return texts


# Crop names that only the Punjab guide uses.
_PUNJABI = {"mash": "black gram", "raya": "mustard", "gobhi sarson": "mustard", "summer mash": "black gram", "guara": "cluster bean"}


def _prose_chunk(source: Source, chapter: str, section: str, lines: List[tuple], topic: str = "", state: str = "") -> dict:
    path = " > ".join(p for p in (topic, chapter, section) if p)
    text = "\n".join(t for _, t in lines).strip()
    return {
        "collection": {"manual": "guide", "state": "state_guide"}.get(source.kind, "report"), "state": state,
        # Under a crop heading the passage is about that crop, whatever other crop a sub-heading mentions.
        "section": path, "crops": crop_keys(_PUNJABI.get(topic.lower(), topic)) or crop_keys(path),
        "page_start": lines[0][0], "page_end": lines[-1][0],
        "text": text, "embed": f"{path}\n{text}" if path else text,
    }


# --- Whole build -------------------------------------------------------------


def _shingles(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + 4]) for i in range(max(1, len(words) - 3))}


def drop_repeats(chunks: List[dict]) -> List[dict]:
    """The two training modules share whole pages. Keep the first copy of each. The same advice given for two
    states, or for two crops, is not a repeat: each farmer must find their own."""
    kept, seen, holders = [], {}, []
    for chunk in chunks:
        if chunk["collection"] == "register":
            key = (chunk["title"], chunk["text"])
            if key not in seen:
                seen[key] = True
                kept.append(chunk)
            continue
        about = (chunk.get("state", ""), *chunk["crops"], chunk["section"].split(" > ")[0]) if chunk["collection"] == "state_guide" else ()
        mine = {(about, s) for s in _shingles(chunk["text"])}
        shared = Counter(h for s in mine for h in seen.get(s, ()))
        best = shared.most_common(1)
        if best and best[0][1] >= 0.8 * len(mine):
            continue
        for s in mine:
            seen.setdefault(s, []).append(len(holders))
        holders.append(chunk)
        kept.append(chunk)
    return kept


_STALE = re.compile(r"weather|rain ?fall|\brain\b|market (rate|price)|mandi|pm.?kisan|samman nidhi|subsid|scheme|insurance|loan", re.I)


def _kcc_states(path: Path) -> Dict[str, List[str]]:
    """Which states gave each answer (scripts/kcc_states.py). Empty when that was not run."""
    saved = path.with_name("kcc_states.json")
    if not saved.exists():
        return {}
    names = {"TAMILNADU": "Tamil Nadu", "ANDAMAN AND NICOBAR": "Andaman & Nicobar Islands", "DADRA AND NAGAR HAVELI": "Dadra & Nagar Haveli and Daman & Diu",
             "DAMAN AND DIU": "Dadra & Nagar Haveli and Daman & Diu", "JAMMU AND KASHMIR": "Jammu & Kashmir"}
    return {h: sorted({names.get(s, s.title()) for s in states}) for h, states in json.loads(saved.read_text())["states"].items()}


def kcc_chunks(path: Path) -> List[dict]:
    """Call-centre answers, except old weather, price and scheme replies, empty calls and any with private details. Answers naming a restricted
    pesticide are kept but marked, and search leaves them out."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = conn.execute("SELECT q.qa_hash, c.query, c.chunk_text FROM kcc_chunks c JOIN kcc_qa q ON q.id = c.qa_id ORDER BY c.id").fetchall()
    conn.close()
    states = _kcc_states(path)
    return [{
        "collection": "kcc", "title": "Kisan Call Centre answer", "section": query, "crops": crop_keys(query),
        "page_start": 0, "page_end": 0, "text": answer, "embed": f"Crop/Query: {query}\nAdvisory: {answer}",
        "restricted": restricted_in(f"{query} {answer}"), "state": ", ".join(states.get(qa_hash, [])),
    } for qa_hash, query, answer in rows if not _STALE.search(query) and not useless_call(query, answer)]


def confirm(records: List[dict], second: Dict[str, list]) -> None:
    """Keep a dose only where a second PDF reader (Docling) found the same row on the same page."""
    def plain(text: str) -> str:
        return re.sub(r"[^a-z0-9.+%]", "", text.lower().replace("–", "-"))

    for record in records:
        if not record["reliable"]:
            continue
        doses = [plain(record[name]) for name in ("ai_dose", "product_dose", "water", "waiting_days") if _has(record[name])]
        pest = set(re.findall(r"[a-z]{4,}", record["target"].lower()))
        agreed = False
        for row in second.get(str(record["page"]), []):
            cells = [plain(c) for c in row["cells"]]
            words = set(re.findall(r"[a-z]{4,}", " ".join(row["cells"]).lower()))
            same_product = not row["product"] or _same(row["product"], record["product"])
            if same_product and all(d in cells for d in doses) and len(pest & words) >= 0.6 * len(pest):
                agreed = True
                break
        record["reliable"] = agreed


def more_sources(source_dir: Path) -> List[Source]:
    """Files added later, listed in ragsource/sources.json, so that a new guide needs no change in the code."""
    listing = source_dir / "sources.json"
    entries = json.loads(listing.read_text()) if listing.exists() else []
    found = []
    for e in entries:
        if e.get("kind", "state") not in ("state", "manual", "report") or not e.get("title") or not (source_dir / e.get("file", "")).is_file():
            raise SystemExit(f"sources.json: needs an existing file, a title and kind state, manual or report: {e}")
        if e.get("kind", "state") == "state" and not e.get("state"):
            raise SystemExit(f"sources.json: which state is {e['file']} for?")
        found.append(Source(glob.escape(e["file"]), e.get("kind", "state"), e["title"], first_page=e.get("first_page", 1),
                            last_page=e.get("last_page", 10_000), state=e.get("state", "")))
    return found


def collect(source_dir: Path, workers: int, second_reader: Optional[dict] = None) -> tuple:
    chunks, sources, listed = [], [], SOURCES + more_sources(source_dir)
    paths = [find_pdf(source, source_dir) for source in listed]
    for extra in sorted(set(source_dir.rglob("*.pdf")) - set(paths)):
        print(f"NOT INCLUDED, add it to sources.json: {extra.relative_to(source_dir)}", flush=True)
    for source, path in zip(listed, paths):
        pages = read_pdf(path, source.first_page, workers, source.last_page)
        if source.kind == "register":
            found = register_records(pages, source.category)
            if second_reader is not None:
                before = [r for r in found if r["reliable"]]
                confirm(found, second_reader[path.name])
                lost = [r for r in before if not r["reliable"]]
                print(f"  second reader agrees on {len(before) - len(lost)} of {len(before)} doses", flush=True)
            made = [{**register_chunk(source, r), "use": r} for r in found]
            doubtful = sum(not r["reliable"] for r in found)
            note = f"{len(found)} approved uses, {doubtful} with unreadable doses"
        else:
            made = prose_chunks(pages, source)
            note = f"{len(made)} sections"
        for chunk in made:
            chunk["title"] = f"{source.title}: {chunk['state']}" if source.chapters else source.title
            # The register is the current approval itself, so only the other documents are checked.
            chunk["restricted"] = [] if source.kind == "register" else restricted_in(f"{chunk['section']} {chunk['text']}")
        chunks += made
        sources.append({"title": source.title, "file": path.name, "sha256": file_digest(path), "kind": source.kind})
        print(f"{path.name}: {note}", flush=True)
    return chunks, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--kcc-db", type=Path, default=DATA_DIR / "kcc_rag.db")
    parser.add_argument("--second-reader", type=Path, help="JSON from scripts.read_with_docling")
    parser.add_argument("--no-vectors", action="store_true", help="only read and chunk; writes nothing")
    args = parser.parse_args()

    chunks, sources = collect(
        args.source_dir, args.workers, json.loads(args.second_reader.read_text()) if args.second_reader else None)
    before = len(chunks)
    chunks = drop_repeats(chunks)
    repeats = before - len(chunks)
    calls = kcc_chunks(args.kcc_db)
    chunks += calls
    print(f"{args.kcc_db.name}: {len(calls)} call-centre answers", flush=True)
    print(f"{len(chunks)} chunks ({repeats} repeats removed), "
          f"{sum(bool(c['restricted']) for c in chunks)} name a restricted pesticide and will not be used", flush=True)
    if args.no_vectors:
        return

    from app.services.embedding_service import MODEL_NAME, embedding_service
    from app.services.knowledge_store import sync

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db = args.out_dir / "knowledge.db"
    result = sync(db, chunks, sources, MODEL_NAME, lambda batch: embedding_service.passages([chunks[at]["embed"] for at in batch]),
                  embedding_service.dimension())
    print(f"{db}: {result['added']} passages added ({result['embedded']} embedded), {result['removed']} removed, {result['unchanged']} unchanged", flush=True)


if __name__ == "__main__":
    main()
