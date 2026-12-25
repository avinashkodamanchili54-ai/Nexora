"""The knowledge database: one SQLite file with the passages, the keyword index and the vector index (sqlite-vec).

`sync` brings it up to date with a new set of passages. Only new or changed passages are embedded, everything else
keeps its vector, and it all happens in one transaction: a crash halfway leaves the old database as it was.
"""

import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List

import numpy as np
import sqlite_vec

_SCHEMA = """
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, collection TEXT NOT NULL, title TEXT NOT NULL, section TEXT NOT NULL,
    crops TEXT NOT NULL, page_start INTEGER NOT NULL, page_end INTEGER NOT NULL,
    text TEXT NOT NULL, restricted TEXT NOT NULL, state TEXT NOT NULL,
    seq INTEGER NOT NULL  -- reading order, so that the next part of a passage is seq + 1
);
CREATE INDEX chunks_seq ON chunks(seq);
CREATE VIRTUAL TABLE chunks_fts USING fts5(section, text, content='chunks', content_rowid='id', tokenize='porter unicode61');
CREATE TABLE pesticide_uses (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id), category TEXT NOT NULL, product TEXT NOT NULL,
    crop TEXT NOT NULL, target TEXT NOT NULL, ai_dose TEXT, product_dose TEXT, water TEXT, waiting_days TEXT,
    instructions TEXT, page INTEGER NOT NULL, reliable INTEGER NOT NULL
);
CREATE TABLE sources (title TEXT, file TEXT, sha256 TEXT, kind TEXT);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def connect(path: Path, write: bool = False) -> sqlite3.Connection:
    conn = sqlite3.connect(path if write else f"file:{path}?mode=ro", uri=not write, isolation_level=None)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def nearest(conn: sqlite3.Connection, vector: np.ndarray, collection: str, ids: Iterable[int], count: int = 30) -> Dict[int, float]:
    """The closest passages of a collection among `ids`, best first, with their cosine similarity."""
    rows = conn.execute(
        "SELECT chunk_id, distance FROM vectors WHERE embedding MATCH ? AND k = ? AND collection = ? "
        "AND chunk_id IN (SELECT value FROM json_each(?)) ORDER BY distance",
        (np.asarray(vector, "float32").tobytes(), count, collection, json.dumps([int(i) for i in ids]))).fetchall()
    return {i: 1 - distance for i, distance in rows}


def similarities(conn: sqlite3.Connection, vector: np.ndarray, ids: Iterable[int]) -> Dict[int, float]:
    rows = conn.execute(
        "SELECT chunk_id, vec_distance_cosine(embedding, ?) FROM vectors WHERE chunk_id IN (SELECT value FROM json_each(?))",
        (np.asarray(vector, "float32").tobytes(), json.dumps([int(i) for i in ids]))).fetchall()
    return {i: 1 - distance for i, distance in rows}


def _key(c: dict) -> tuple:
    return c["collection"], c["title"], c["section"], c["text"], c["page_start"]


def sync(path: Path, chunks: List[dict], sources: List[dict], model: str, embed: Callable[[List[int]], np.ndarray], dimension: int) -> dict:
    """Make the database hold exactly `chunks`. `embed` gets positions in `chunks` and returns their vectors."""
    path = Path(path)
    conn = connect(path, write=True)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'meta'").fetchone():
            built = conn.execute("SELECT value FROM meta WHERE key = 'embedding_model'").fetchone()[0]
            if built != model:
                raise RuntimeError(f"{path} was built with {built}. Build into a new folder to change the model.")
        else:
            conn.executescript(_SCHEMA)
            conn.execute(f"CREATE VIRTUAL TABLE vectors USING vec0(chunk_id INTEGER PRIMARY KEY, collection TEXT PARTITION KEY, "
                         f"embedding FLOAT[{int(dimension)}] distance_metric=cosine)")
            conn.execute("INSERT INTO meta VALUES ('embedding_model', ?)", (model,))

        stored, same_text = defaultdict(list), {}
        for i, *key in conn.execute("SELECT id, collection, title, section, text, page_start FROM chunks ORDER BY id"):
            stored[tuple(key)].append(i)
            same_text[key[0], key[2], key[3]] = i  # these three decide what is embedded
        ids: List[int] = [stored[k].pop(0) if stored.get(k := _key(c)) else 0 for c in chunks]
        gone = [i for left in stored.values() for i in left]
        new = [at for at, i in enumerate(ids) if not i]
        # A passage that only moved to another page or got a new title keeps its vector.
        vectors: Dict[int, bytes] = {}
        for at in new:
            c = chunks[at]
            if old := same_text.get((c["collection"], c["section"], c["text"])):
                vectors[at] = conn.execute("SELECT embedding FROM vectors WHERE chunk_id = ?", (old,)).fetchone()[0]
        # Similar lengths together, so short rows are not padded to the longest text. Small batches keep memory low.
        todo = sorted((at for at in new if at not in vectors), key=lambda at: len(chunks[at].get("embed", chunks[at]["text"])))
        for start in range(0, len(todo), 512):
            batch = todo[start : start + 512]
            for at, vector in zip(batch, np.asarray(embed(batch), "float32")):
                vectors[at] = vector.tobytes()
            print(f"  embedded {min(start + 512, len(todo))}/{len(todo)}", flush=True)

        conn.execute("BEGIN IMMEDIATE")  # everything slow is done, so the app waits only a moment
        try:
            conn.execute("DELETE FROM pesticide_uses")
            conn.executemany("DELETE FROM vectors WHERE chunk_id = ?", [(i,) for i in gone])
            conn.executemany("DELETE FROM chunks WHERE id = ?", [(i,) for i in gone])
            following = (conn.execute("SELECT max(id) FROM chunks").fetchone()[0] or 0) + 1
            for at in new:
                ids[at], following = following, following + 1
            row = lambda at, c: (" ".join(c["crops"]), c["page_end"], ", ".join(c["restricted"]), c.get("state", ""), at + 1)
            fresh = set(new)
            conn.executemany("UPDATE chunks SET crops = ?, page_end = ?, restricted = ?, state = ?, seq = ? WHERE id = ?",
                             [(*row(at, c), ids[at]) for at, c in enumerate(chunks) if at not in fresh])
            conn.executemany(
                "INSERT INTO chunks (id, collection, title, section, text, page_start, crops, page_end, restricted, state, seq) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(ids[at], *_key(chunks[at]), *row(at, chunks[at])) for at in new])
            conn.executemany("INSERT INTO vectors (chunk_id, collection, embedding) VALUES (?,?,?)",
                             [(ids[at], chunks[at]["collection"], vectors[at]) for at in new])
            conn.executemany(
                "INSERT INTO pesticide_uses VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [(ids[at], u["category"], u["product"], u["crop"], u["target"],
                  *((u[n] if u["reliable"] else None) for n in ("ai_dose", "product_dose", "water", "waiting_days", "instructions")),
                  u["page"], int(u["reliable"])) for at, c in enumerate(chunks) if (u := c.get("use"))])
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
            conn.execute("DELETE FROM sources")
            conn.executemany("INSERT INTO sources VALUES (:title, :file, :sha256, :kind)", sources)
            conn.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [
                ("chunks", str(len(chunks))), ("built_at", datetime.now(timezone.utc).isoformat())])
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        return {"added": len(new), "embedded": len(todo), "removed": len(gone), "unchanged": len(chunks) - len(new)}
    finally:
        conn.close()
