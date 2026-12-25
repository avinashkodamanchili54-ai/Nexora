"""Search over the one knowledge database: pesticide registers, state crop guides, farming guides, ICAR report, call-centre answers.

Each collection is searched on its own (meaning + keywords), so 28,000 call-centre answers cannot push out
the official register. Built by scripts/build_knowledge_base.py.
"""

import logging
import re
import sqlite3
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from app.config import DATA_DIR
from app.services.call_safety import names_fertiliser, names_pesticide, normalise, numbers_in
from app.services.embedding_service import MODEL_NAME, embedding_service
from app.services.india_places import state_named
from app.services.knowledge_store import connect, nearest, similarities
from app.services.knowledge_terms import CROP_NAMES, asks_live, crop_keys, pest_keys, preparation_names, restricted_in, target_keys, topic_words, useless_call, wants_organic

log = logging.getLogger("rag")

DB_PATH = DATA_DIR / "knowledge.db"
# How many passages of each kind the assistant sees, in this order.
LIMITS = {"register": 3, "state_guide": 3, "guide": 2, "kcc": 3, "report": 1}
# e5 gives unrelated text a high score too, so each kind has its own floor. Below it, nothing was found.
MIN_SIMILARITY = {"register": 0.0, "state_guide": 0.83, "guide": 0.83, "kcc": 0.85, "report": 0.86}  # register rows need the right crop and pest instead
OWN_STATE = 0.004  # about 15 places in the ranking, for a past call from the farmer's own state
_WORD = re.compile(r"[0-9A-Za-z\u0900-\u0D7F]+")
_COMMON = set("the and for how what when which can should does with from are was has have you your crop plant is in on of to my do".split())


@dataclass(frozen=True)
class Hit:
    collection: str
    title: str
    section: str
    text: str
    page: int
    similarity: float
    state: str = ""  # the states it was written for, or "" when it is for the whole country or not known
    elsewhere: bool = False  # written for another state than the farmer's
    full: str = ""  # a state guide's text with its pesticide amounts, for a caller that checks what is said against it

    @property
    def source(self) -> str:
        name = f"{self.title}, page {self.page}" if self.page else self.title
        if self.state and not any(s in self.title for s in self.state.split(", ")):
            name = f"{name} ({self.state})"
        return f"{name}, written for another state" if self.elsewhere else name


class KnowledgeService:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._built = ""  # which build the lists below belong to
        self._lock = threading.Lock()
        self._ids: Dict[str, np.ndarray] = {}
        self._crops: Dict[int, frozenset] = {}
        self._pests: Dict[int, frozenset] = {}
        self._states: Dict[int, frozenset] = {}
        self._other: Dict[int, str] = {}  # guide passages about a plant that is not in our crop list

    def is_ready(self) -> bool:
        return self.db_path.exists()

    def _load(self, conn: sqlite3.Connection) -> None:
        meta = dict(conn.execute("SELECT key, value FROM meta"))
        if self._built == meta["built_at"]:  # changes when files were added, so the app needs no restart
            return
        built_with = meta["embedding_model"]
        if built_with != MODEL_NAME:
            raise RuntimeError(f"The knowledge base was built with {built_with}, but the app uses {MODEL_NAME}")
        rows = conn.execute("SELECT id, collection, crops, section, text, state FROM chunks ORDER BY id").fetchall()
        uses = conn.execute("SELECT chunk_id, target, category FROM pesticide_uses WHERE reliable").fetchall()
        self._pests = {i: frozenset(target_keys(target, category)) for i, target, category in uses}
        usable = {
            i for i, collection, _, section, text, _ in rows
            if not restricted_in(f"{section} {text}")  # checked here too, so a longer list works without a new build
            and (collection != "register" or i in self._pests)
            and not (collection == "kcc" and useless_call(section, text))}
        self._crops = {row[0]: frozenset(_split_crops(row[2])) for row in rows}
        self._states = {row[0]: frozenset(filter(None, row[5].split(", "))) for row in rows}
        self._other = {i: plant for i, name, crops, section, _, _ in rows
                       if name in ("guide", "state_guide") and not crops and (plant := _other_plant(section, name == "state_guide"))}
        self._ids = {name: np.array([r[0] for r in rows if r[1] == name and r[0] in usable], dtype=np.int64) for name in LIMITS}
        self._built = meta["built_at"]

    def search(self, question: str, crop: str = "", only: Iterable[str] = tuple(LIMITS), state: str = "") -> List[Hit]:
        """The best passages of each kind in `only`. `state` is the farm's state; a state named in the question comes first. Empty when nothing is close enough or the database is missing."""
        if not self.is_ready():
            return []
        try:
            conn = connect(self.db_path)
            try:
                conn.execute("BEGIN")  # one view of the database, also while it is being updated
                with self._lock:
                    self._load(conn)
                return self._search(conn, question, crop, set(only), state_named(question) or state)
            finally:
                conn.close()
        except (sqlite3.Error, RuntimeError, ValueError, OSError, AttributeError, KeyError) as exc:
            log.error("Knowledge search failed: %s", exc)
            return []

    def _recipes(self, conn: sqlite3.Connection, wanted: set) -> set:
        return _recipe_rows(conn.execute("SELECT id, section, text FROM chunks WHERE collection = 'guide' AND text LIKE '%ingredients%'"), wanted)

    def _search(self, conn: sqlite3.Connection, question: str, crop: str, only: set, home: str = "") -> List[Hit]:
        named = crop_keys(question)
        crops = set(named or crop_keys(crop))
        pests, organic = set(pest_keys(question)), wants_organic(question)
        # English names are added because the model knows few local pest names. The crop from the profile is
        # not: it would make every text about that crop look like a match.
        preparations = preparation_names(question)
        # Farmers say this for several diseases, so it helps the search but never picks a pesticide.
        hint = ["blight"] if "झुलसा" in question else []
        query = " ".join([question, *preparations, *sorted(pests), *named, *hint, *topic_words(question)])
        vector = embedding_service.query(query)
        words = [w for w in _WORD.findall(query.lower()) if len(w) > 2 and w not in _COMMON][:16]
        match = " OR ".join(f'"{w}"' for w in words)

        asked = (question, vector, match, preparations, pests, organic)
        hits: List[Hit] = []
        for name, limit in LIMITS.items():
            if name not in only or (name in ("kcc", "state_guide") and asks_live(question)):
                continue
            ids = self._ids[name]
            # A register row counts only for its own crop. Other text may also be about no crop in particular.
            # And only for a pest the farmer named: a dose for the wrong pest is worse than no dose.
            if name == "register" and (organic or not pests):
                continue
            allowed = np.array([bool(crops & self._crops[i] and pests & self._pests[i]) if name == "register" else
                                (not crops or not self._crops[i] or bool(crops & self._crops[i]))
                                and not (named and i in self._other and self._other[i] not in question.lower()) for i in ids], dtype=bool)
            ids = ids[allowed]
            if not len(ids):
                continue
            own = np.array([home in self._states[i] for i in ids], dtype=bool)
            if name == "kcc" and home and any(h.collection == "state_guide" and not h.elsewhere for h in hits):
                # The state's own guide answers this, so calls known to come from other states would only confuse it.
                local = np.array([mine or not self._states[i] for i, mine in zip(ids, own)], dtype=bool)
                ids, own = ids[local], own[local]
            if name == "state_guide" and home:
                found = self._rank(conn, name, limit, ids[own], *asked, prefer=set(ids[own].tolist()))
                # Sowing dates and varieties differ by state, so another state's advice is only a labelled last resort.
                hits += found or [replace(h, elsewhere=True) for h in self._rank(conn, name, 1, ids[~own], *asked)]
            else:
                hits += self._rank(conn, name, limit, ids, *asked, prefer=set(ids[own].tolist()) if home else set())
        return hits

    def _rank(self, conn: sqlite3.Connection, name: str, limit: int, ids: np.ndarray, question: str, vector, match: str,
              preparations: list, pests: set, organic: bool, prefer: Iterable[int] = ()) -> List[Hit]:
        """The best `limit` passages among `ids`, by meaning and keywords together."""
        hits: List[Hit] = []
        if len(ids):
            score: Dict[int, float] = {}
            similarity: Dict[int, float] = {}
            if vector is not None:
                similarity = nearest(conn, vector, name, ids)
                score = {i: 1 / (60 + rank) for rank, i in enumerate(similarity)}
            if match:
                allowed_ids, rank = set(ids.tolist()), 0
                for (i,) in conn.execute(
                    "SELECT c.id FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                    "WHERE chunks_fts MATCH ? AND c.collection = ? ORDER BY bm25(chunks_fts, 2.0, 1.0) LIMIT 200", (match, name)):
                    if i in allowed_ids and rank < 30:
                        score[i] = score.get(i, 0) + 1 / (60 + rank)
                        rank += 1
            recipes = self._recipes(conn, set(preparations)) if name == "guide" and preparations and "semi" not in question.lower() else set()
            for i in recipes & set(ids.tolist()):
                score[i] = score.get(i, 0) + 1
            for i in set(score) & set(prefer):
                score[i] += OWN_STATE
            if vector is not None:  # those found by their words alone
                similarity.update(similarities(conn, vector, set(score) - set(similarity)))
            # A preparation named in the question is found by its name, so the guide may match less closely.
            # So may a state guide's own chapter on the crop in the question: short questions in Indian languages score lower.
            close = (name == "guide" and preparations) or (name == "state_guide" and crop_keys(question) and prefer)
            floor = 0.80 if close else MIN_SIMILARITY[name]
            best = [i for i in sorted(score, key=score.get, reverse=True) if vector is None or similarity[i] >= floor]
            seen = set()
            for i in best:
                title, section, text, page, state = conn.execute(
                    "SELECT title, section, text, page_start, state FROM chunks WHERE id = ?", (i,)).fetchone()
                if text.lower() in seen or (organic and names_pesticide(text)) or (
                        name == "state_guide" and pests and not pests & set(pest_keys(f"{section} {text}"))):
                    continue
                if name == "state_guide" and sum(h.title == title for h in hits) == 2:
                    continue  # leave room for the state's other guide, which may be newer
                seen.add(text.lower())
                if i in recipes:  # half a recipe would sound like a complete one
                    text = "\n".join([text] + [t for (t,) in conn.execute(
                        "SELECT text FROM chunks WHERE seq = (SELECT seq + 1 FROM chunks WHERE id = ?) AND title = ? AND section = ?", (i, title, section))])
                if name == "kcc" and (pests or not _amounts_are_safe(text)):
                    text = without_amounts(text)
                full = text if name == "state_guide" else ""
                if name == "state_guide":
                    text = without_pesticide_amounts(text)
                hits.append(Hit(name, title, section, text, page, round(similarity.get(i, 0.0), 3), state, full=full))
                if len(seen) == limit:
                    break
        return hits


def _recipe_rows(rows, wanted: set) -> set:
    """Passages that start the recipe of a wanted preparation, under that preparation's own heading."""
    return {i for i, section, text in rows if "ingredients" in text[:200].lower() and wanted & set(preparation_names(section.split(">")[-1]))}


def _other_plant(section: str, by_heading: bool = False) -> str:
    """'TAPIOCA [CASSAVA] (Manihot esculenta) > Varieties' gives 'tapioca'."""
    found = re.search(r"([A-Z]{4,})[^>()]*\([A-Z][a-z]+ (?:[a-z]+|spp)", section)
    if not found and by_heading:  # the state guides put the crop first: 'SUNNHEMP > Sowing'
        found = re.match(r"([A-Z]{4,})(?= >|$)|([A-Z][A-Za-z ]{3,}?) ;", section)
    return next(g for g in found.groups() if g).lower() if found else ""


def _split_crops(stored: str) -> List[str]:
    """The build joins crop keys with spaces, and a few keys have a space in them ('black gram')."""
    words, found = stored.split(), []
    while words:
        size = 2 if " ".join(words[:2]) in CROP_NAMES else 1
        found.append(" ".join(words[:size]))
        words = words[size:]
    return found


# --- Amounts in a reply ------------------------------------------------------

_UNIT = (r"(?:ml|mili|millilit\w*|g|gr|gms?|grams?|kgs?|kilo\w*|l|lit(?:er|re)s?|lt|cc|%|percent"
         r"|మి\.? ?లీ|మిల్లీ ?లీ|గ్రా|కిలో|కేజీ|లీట|శాతం|मि\.? ?ली|मिली|ग्राम|किलो|लीटर|प्रतिशत"
         r"|மி\.? ?லி|கிராம்|கிலோ|லிட்ட|ಮಿ\.? ?ಲೀ|ಗ್ರಾಂ|ಕೆ\.? ?ಜಿ|ಕಿಲೋ|ಲೀಟ)")
_AMOUNT = re.compile(rf"(\d+(?:[.,]\d+)*)(?: ?(?:-|–|to|నుండి|నుంచి|से) ?(\d+(?:[.,]\d+)*))? ?{_UNIT}(?![a-z])")


_PERCENT = re.compile(r"%|percent|శాతం|प्रतिशत")
_ACRE = re.compile(r"\bacres?\b|ఎకర|एकड़|एकड़|एकर|ஏக்க|ಎಕರೆ")
_NOT_PESTICIDE = re.compile(r"\bseeds?\b|neem|jeev?amr|cow ?(dung|urine)|compost|manure|fym|వేప|నీమ్|విత్తన|नीम|गोबर|गोमूत्र|बीज", re.I)


def without_amounts(text: str) -> str:
    """The advice stays and its amounts go. Percentages stay: they are part of product names."""
    return re.sub(_AMOUNT.pattern, lambda m: m.group() if _PERCENT.search(m.group()) else "(amount removed)", text, flags=re.I)


_SPRAY = re.compile(r"spray|dust|drench|insecticid|fungicid|herbicid|weedicid|pesticid|\b\d+ ?(?:EC|SC|SL|WP|WG|WDG|SP|SG|SE|OD|CS|DF|EW|WS|FS|GR|G)\b", re.I)
_NATURAL = re.compile(r"neem|jeev?amr|jivamr|kashayam|astra|cow ?(dung|urine)|butter ?milk|trichoderma|pseudomonas|bacillus|azospirillum|rhizobium", re.I)


def without_pesticide_amounts(text: str) -> str:
    """State guides give many pesticide doses, per acre and under brand names. Only the register may state a dose, so
    a sentence keeps its amounts only when it is plainly about something else, such as seed rate or fertiliser."""
    parts = re.split(r"(?<=[.;!?])(?=\s)|\n(?=\s*[•\d(])", text)
    risky = [names_pesticide(p) or bool(_SPRAY.search(p) and not _NATURAL.search(p) and not names_fertiliser(p)) for p in parts]
    # "Repeat with 250 ml after 15 days" follows the sentence that names the product.
    return re.sub(r"\n{2,}", "\n", "\n".join(
        without_amounts(p.strip()) if risky[i] or (i and risky[i - 1] and not names_fertiliser(p)) else p.strip() for i, p in enumerate(parts)))


def _amounts_are_safe(text: str) -> bool:
    """Fertiliser, seed and natural preparations. A pesticide written in a script we do not list is not
    recognised by name, so anything else is treated as a possible pesticide."""
    return not names_pesticide(text) and (names_fertiliser(text) or bool(_NOT_PESTICIDE.search(text)))


def unsupported_amounts(reply: str, hits: Iterable[Hit], farmer_said: str = "") -> List[str]:
    """Amounts in the reply that no source states. Old call-centre doses were already taken out of the hits.
    The register is per hectare, so 'per acre' next to register amounts is a wrong conversion."""
    hits = list(hits)
    known = numbers_in([farmer_said] + [h.text for h in hits])
    amounts = [n.replace(",", "") for pair in _AMOUNT.findall(normalise(reply)) for n in pair if n]
    register = [h.text for h in hits if h.collection == "register"]
    if amounts and register and _ACRE.search(normalise(reply)) and not any(_ACRE.search(normalise(t)) for t in register):
        return amounts
    return [n for n in amounts if n not in known]


knowledge_service = KnowledgeService()
