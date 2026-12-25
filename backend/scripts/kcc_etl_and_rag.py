"""
Kisan Call Center (KCC) ETL & RAG Database Builder for Nexora.

Source API:
  https://api.data.gov.in/resource/cef25fe2-9231-4128-8aec-2c948fedd43f

Pipeline:
1. Fetch KCC records across all Indian States/UTs and years (resumable, multi-threaded).
2. Strip all metadata/waste columns and keep ONLY `query` (`QueryText`) and `answer` (`KccAns`).
3. Clean whitespace, drop empty/NA/junk rows, deduplicate `(query, answer)` pairs, and save CSV.
4. Load into SQLite database table `kcc_qa` + FTS5 BM25 RAG index (`kcc_rag.db`).
5. Optionally upload to Supabase PostgreSQL `kcc_qa` table if `psycopg2` is installed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

KCC_RESOURCE_URL = "https://api.data.gov.in/resource/cef25fe2-9231-4128-8aec-2c948fedd43f"
DEFAULT_API_KEY = "579b464db66ec23bdd0000016442450d544146246cbd19414d9f01f4"

INDIAN_STATES: List[str] = [
    "ANDHRA PRADESH",
    "ARUNACHAL PRADESH",
    "ASSAM",
    "BIHAR",
    "CHHATTISGARH",
    "GOA",
    "GUJARAT",
    "HARYANA",
    "HIMACHAL PRADESH",
    "JHARKHAND",
    "KARNATAKA",
    "KERALA",
    "MADHYA PRADESH",
    "MAHARASHTRA",
    "MANIPUR",
    "MEGHALAYA",
    "MIZORAM",
    "NAGALAND",
    "ODISHA",
    "PUNJAB",
    "RAJASTHAN",
    "SIKKIM",
    "TAMILNADU",
    "TELANGANA",
    "TRIPURA",
    "UTTAR PRADESH",
    "UTTARAKHAND",
    "WEST BENGAL",
    "JAMMU AND KASHMIR",
    "DELHI",
    "PUDUCHERRY",
    "CHANDIGARH",
    "ANDAMAN AND NICOBAR",
    "DADRA AND NAGAR HAVELI",
    "DAMAN AND DIU",
    "LAKSHADWEEP",
    "LADAKH",
]

DEFAULT_YEARS: List[int] = list(range(2009, 2027))
JUNK_VALUES = {"", "na", "n/a", "none", "null", "nil", "-", "--", "not applicable"}
_WS_RE = re.compile(r"\s+")


def normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    return _WS_RE.sub(" ", str(text)).strip()


def clean_kcc_row(raw: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """Keep ONLY cleaned (query, answer); return None for junk/empty rows."""
    q = normalize_text(raw.get("QueryText") or raw.get("query"))
    a = normalize_text(raw.get("KccAns") or raw.get("answer"))
    if q.lower() in JUNK_VALUES or a.lower() in JUNK_VALUES:
        return None
    if len(q) < 5 or len(a) < 5:
        return None
    return q, a


def qa_hash(query: str, answer: str) -> str:
    return hashlib.sha1(f"{query}\x1f{answer}".encode("utf-8")).hexdigest()


def fetch_kcc_csv_page(
    api_key: str,
    state: Optional[str],
    year: Optional[int],
    offset: int,
    limit: int = 1000,
    retries: int = 3,
    timeout: int = 30,
) -> List[Dict[str, str]]:
    """Fetch a single CSV page from data.gov.in KCC API with retries."""
    params: Dict[str, str] = {
        "api-key": api_key,
        "format": "csv",
        "limit": str(limit),
        "offset": str(offset),
    }
    if state:
        params["filters[StateName]"] = state
    if year is not None:
        params["filters[year]"] = str(year)

    url = f"{KCC_RESOURCE_URL}?{urllib.parse.urlencode(params)}"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Nexora-KCC-ETL/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            if not text.strip() or text.lstrip().startswith("{"):
                # API occasionally returns JSON error body
                return []
            reader = csv.DictReader(io.StringIO(text))
            return list(reader)
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    print(f"[WARN] Failed state={state} year={year} offset={offset}: {last_err}", flush=True)
    return []


def download_and_clean_kcc(
    api_key: str,
    csv_out: Path,
    states: Sequence[str],
    years: Sequence[int],
    max_per_state_year: int = 1000,
    page_limit: int = 1000,
    workers: int = 6,
) -> int:
    """Download KCC data across states & years, strip waste columns, and write clean query,answer CSV."""
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()
    total_written = 0

    # Seed deduplication set if resuming/appending or overwriting cleanly
    tasks: List[Tuple[str, int, int]] = []
    pages_per_pair = 1 if max_per_state_year > 0 and max_per_state_year <= page_limit else (
        (max_per_state_year + page_limit - 1) // page_limit if max_per_state_year > 0 else 1
    )

    for st in states:
        for yr in years:
            for p_idx in range(pages_per_pair):
                tasks.append((st, yr, p_idx * page_limit))

    print(
        f"[KCC] Fetching {len(tasks)} slice(s) across {len(states)} state(s) x {len(years)} year(s) "
        f"(workers={workers}, page_limit={page_limit})...",
        flush=True,
    )

    with csv_out.open("w", newline="", encoding="utf-8") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(["query", "answer"])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(fetch_kcc_csv_page, api_key, st, yr, off, page_limit): (st, yr, off)
                for st, yr, off in tasks
            }
            done_cnt = 0
            for fut in as_completed(fut_map):
                done_cnt += 1
                rows = fut.result()
                for raw in rows:
                    cleaned = clean_kcc_row(raw)
                    if cleaned is None:
                        continue
                    q, a = cleaned
                    h = qa_hash(q, a)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    writer.writerow([q, a])
                    total_written += 1

                if done_cnt % 50 == 0 or done_cnt == len(tasks):
                    print(
                        f"  [Progress] {done_cnt}/{len(tasks)} slices | unique Q&A={total_written}",
                        flush=True,
                    )

    print(f"[KCC] Saved {total_written} clean (query, answer) rows to {csv_out}", flush=True)
    return total_written


_BOILERPLATE_RE = re.compile(
    r"^(?:farmer asked query on|asking about|information about|query\s*:|question\s*:|கேள்வி\s*:)\s*",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\s+--\s+|\s+\|\s+")
_NOISE_ANSWER_RE = re.compile(
    r"^(?:thank\s*you(?:\s+for\s+calling)?|thanks|थैंक\s*यू(?:\s+फॉर\s+कालिंग)?|ok|okay|noted)[\s.!।]*$",
    re.IGNORECASE,
)


def clean_boilerplate(text: str) -> str:
    cleaned = _BOILERPLATE_RE.sub("", normalize_text(text)).strip(" :-|")
    return cleaned or normalize_text(text)


def is_low_value_answer(answer: str) -> bool:
    a = normalize_text(answer)
    if len(a) < 12 or _NOISE_ANSWER_RE.match(a):
        return True
    return False


def chunk_qa_pair(
    query: str,
    answer: str,
    max_words: int = 90,
    overlap_words: int = 20,
) -> List[str]:
    """Split a KCC answer into overlapping sentence-aware chunks (each <= max_words)."""
    clean_a = normalize_text(answer)
    if not clean_a:
        return []
    words = clean_a.split()
    if len(words) <= max_words:
        return [clean_a]

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(clean_a) if s.strip()]
    chunks: List[str] = []
    cur_sents: List[str] = []
    cur_words = 0

    for sent in sentences:
        sw = sent.split()
        if len(sw) > max_words:
            if cur_sents:
                chunks.append(" ".join(cur_sents))
                cur_sents, cur_words = [], 0
            step = max(1, max_words - overlap_words)
            for i in range(0, len(sw), step):
                part = " ".join(sw[i : i + max_words])
                if part:
                    chunks.append(part)
            continue

        if cur_words + len(sw) > max_words and cur_sents:
            chunks.append(" ".join(cur_sents))
            # Carry sentence/word overlap into next chunk for boundary continuity
            tail_words = " ".join(cur_sents).split()[-overlap_words:]
            tail_str = " ".join(tail_words)
            cur_sents = [tail_str, sent] if tail_str else [sent]
            cur_words = len(tail_words) + len(sw)
        else:
            cur_sents.append(sent)
            cur_words += len(sw)

    if cur_sents:
        chunks.append(" ".join(cur_sents))
    return chunks


def build_sqlite_rag_db(csv_path: Path, db_path: Path) -> int:
    """Load clean (query, answer) CSV into `kcc_qa` + sentence-chunked `kcc_chunks` & FTS5 RAG indexes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kcc_qa (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                qa_hash TEXT NOT NULL UNIQUE
            );
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS kcc_qa_fts USING fts5(
                query,
                answer,
                content='kcc_qa',
                content_rowid='id',
                tokenize='porter unicode61'
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kcc_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                qa_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                query TEXT NOT NULL,
                chunk_text TEXT NOT NULL,
                FOREIGN KEY(qa_id) REFERENCES kcc_qa(id)
            );
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS kcc_chunks_fts USING fts5(
                query,
                chunk_text,
                content='kcc_chunks',
                content_rowid='id',
                tokenize='porter unicode61'
            );
            """
        )

        batch: List[Tuple[str, str, str]] = []
        inserted = 0
        with csv_path.open("r", encoding="utf-8", newline="") as f_in:
            reader = csv.DictReader(f_in)
            for row in reader:
                q = clean_boilerplate(row.get("query") or "")
                a = normalize_text(row.get("answer"))
                if not q or not a or is_low_value_answer(a):
                    continue
                batch.append((q, a, qa_hash(q, a)))
                if len(batch) >= 2000:
                    cur = conn.executemany(
                        "INSERT OR IGNORE INTO kcc_qa (query, answer, qa_hash) VALUES (?, ?, ?)",
                        batch,
                    )
                    inserted += cur.rowcount if cur.rowcount > 0 else 0
                    batch.clear()
            if batch:
                cur = conn.executemany(
                    "INSERT OR IGNORE INTO kcc_qa (query, answer, qa_hash) VALUES (?, ?, ?)",
                    batch,
                )
                inserted += cur.rowcount if cur.rowcount > 0 else 0

        # Rebuild chunk table cleanly from kcc_qa so chunking strategy is always consistent
        conn.execute("DELETE FROM kcc_chunks;")
        chunk_batch: List[Tuple[int, int, str, str]] = []
        for qa_id, q_txt, a_txt in conn.execute("SELECT id, query, answer FROM kcc_qa;"):
            for c_idx, chunk in enumerate(chunk_qa_pair(q_txt, a_txt)):
                chunk_batch.append((qa_id, c_idx, q_txt, chunk))
                if len(chunk_batch) >= 3000:
                    conn.executemany(
                        "INSERT INTO kcc_chunks (qa_id, chunk_index, query, chunk_text) VALUES (?, ?, ?, ?)",
                        chunk_batch,
                    )
                    chunk_batch.clear()
        if chunk_batch:
            conn.executemany(
                "INSERT INTO kcc_chunks (qa_id, chunk_index, query, chunk_text) VALUES (?, ?, ?, ?)",
                chunk_batch,
            )

        conn.execute("INSERT INTO kcc_qa_fts(kcc_qa_fts) VALUES('rebuild');")
        conn.execute("INSERT INTO kcc_chunks_fts(kcc_chunks_fts) VALUES('rebuild');")
        conn.commit()
        total_rows = conn.execute("SELECT COUNT(*) FROM kcc_qa;").fetchone()[0]
        total_chunks = conn.execute("SELECT COUNT(*) FROM kcc_chunks;").fetchone()[0]
        print(
            f"[RAG DB] SQLite={db_path} | total_qa={total_rows} | total_chunks={total_chunks} | FTS5 rebuilt.",
            flush=True,
        )
        return int(total_rows)
    finally:
        conn.close()


def build_faiss_vector_db(
    db_path: Path,
    faiss_out: Path,
    model_name: str = "intfloat/multilingual-e5-small",
    batch_size: int = 256,
    stream_chunk_size: int = 4096,
) -> int:
    """Stream chunks from SQLite, encode with E5 on GPU/CPU, and store in FAISS IndexFlatIP."""
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[FAISS] Loading embedding model={model_name} on device={device}...", flush=True)
    model = SentenceTransformer(model_name, device=device)
    dim = int(model.get_sentence_embedding_dimension())

    index = faiss.IndexFlatIP(dim)
    chunk_ids: List[int] = []

    conn = sqlite3.connect(str(db_path))
    try:
        total = conn.execute("SELECT COUNT(*) FROM kcc_chunks;").fetchone()[0]
        print(f"[FAISS] Streaming {total} chunks (stream={stream_chunk_size}, batch={batch_size})...", flush=True)
        cur = conn.execute("SELECT id, query, chunk_text FROM kcc_chunks ORDER BY id;")

        processed = 0
        while True:
            rows = cur.fetchmany(stream_chunk_size)
            if not rows:
                break
            ids_batch = [int(r[0]) for r in rows]
            passages = [f"passage: Crop/Query: {r[1]}\nAdvisory: {r[2]}" for r in rows]
            embs = model.encode(
                passages,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32")
            index.add(embs)
            chunk_ids.extend(ids_batch)
            processed += len(rows)
            if processed % (stream_chunk_size * 2) == 0 or processed == total:
                print(f"  [FAISS] Vectorized {processed}/{total} chunks", flush=True)
    finally:
        conn.close()

    faiss_out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_out))
    ids_path = faiss_out.with_suffix(".ids.npy")
    np.save(str(ids_path), np.asarray(chunk_ids, dtype=np.int64))
    meta_path = faiss_out.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "vector_db": "FAISS IndexFlatIP (exact cosine similarity)",
                "embedding_model": model_name,
                "dimension": dim,
                "total_vectors": int(index.ntotal),
                "faiss_path": str(faiss_out),
                "ids_path": str(ids_path),
            },
            indent=2,
        )
    )
    print(f"[FAISS] Saved {index.ntotal} vectors ({dim}-d) to {faiss_out}", flush=True)
    return int(index.ntotal)


def upload_to_supabase(csv_path: Path, dsn: str, max_rows: int = 50000) -> int:
    """Create `kcc_qa` table + GIN FTS index in Supabase Postgres and upload rows."""
    try:
        import psycopg2
        from psycopg2.extras import execute_values
    except ImportError as exc:
        print(f"[Supabase] Skipping upload (psycopg2 not installed): {exc}", flush=True)
        return 0

    conn = psycopg2.connect(dsn, connect_timeout=15)
    uploaded = 0
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS kcc_qa (
                    id BIGSERIAL PRIMARY KEY,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    qa_hash TEXT UNIQUE
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_kcc_qa_fts
                ON kcc_qa USING gin (to_tsvector('simple', query || ' ' || answer));
                """
            )
        conn.commit()

        batch: List[Tuple[str, str, str]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as f_in:
            reader = csv.DictReader(f_in)
            for row in reader:
                if uploaded >= max_rows:
                    break
                q = normalize_text(row.get("query"))
                a = normalize_text(row.get("answer"))
                if not q or not a:
                    continue
                batch.append((q, a, qa_hash(q, a)))
                if len(batch) >= 1000:
                    with conn.cursor() as cur:
                        execute_values(
                            cur,
                            "INSERT INTO kcc_qa (query, answer, qa_hash) VALUES %s ON CONFLICT (qa_hash) DO NOTHING",
                            batch,
                        )
                    conn.commit()
                    uploaded += len(batch)
                    batch.clear()
            if batch and uploaded < max_rows:
                batch = batch[: max_rows - uploaded]
                with conn.cursor() as cur:
                    execute_values(
                        cur,
                        "INSERT INTO kcc_qa (query, answer, qa_hash) VALUES %s ON CONFLICT (qa_hash) DO NOTHING",
                        batch,
                    )
                conn.commit()
                uploaded += len(batch)
        print(f"[Supabase] Uploaded {uploaded} rows into `kcc_qa`.", flush=True)
        return uploaded
    finally:
        conn.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_data_dir = Path(__file__).resolve().parents[1] / "local_data"
    p = argparse.ArgumentParser(description="Download, clean, and index Kisan Call Center Q&A RAG DB")
    p.add_argument("--api-key", default=DEFAULT_API_KEY)
    p.add_argument("--csv-out", default=str(default_data_dir / "kcc_qa_clean.csv"))
    p.add_argument("--db-out", default=str(default_data_dir / "kcc_rag.db"))
    p.add_argument("--states", nargs="+", default=INDIAN_STATES)
    p.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS)
    p.add_argument("--max-per-state-year", type=int, default=200)
    p.add_argument("--page-limit", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--build-faiss", action="store_true")
    p.add_argument("--faiss-out", default=str(default_data_dir / "kcc_vectors.faiss"))
    p.add_argument("--embedding-model", default="intfloat/multilingual-e5-small")
    p.add_argument("--embed-batch-size", type=int, default=256)
    p.add_argument("--upload-supabase", action="store_true")
    p.add_argument("--supabase-dsn", default=os.getenv("SUPABASE_DB_URL", ""))
    p.add_argument("--max-supabase-rows", type=int, default=50000)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    csv_path = Path(args.csv_out)
    db_path = Path(args.db_out)

    if not args.skip_download:
        download_and_clean_kcc(
            api_key=args.api_key,
            csv_out=csv_path,
            states=args.states,
            years=args.years,
            max_per_state_year=args.max_per_state_year,
            page_limit=args.page_limit,
            workers=args.workers,
        )
    build_sqlite_rag_db(csv_path, db_path)
    if args.build_faiss:
        build_faiss_vector_db(
            db_path=db_path,
            faiss_out=Path(args.faiss_out),
            model_name=args.embedding_model,
            batch_size=args.embed_batch_size,
        )
    if args.upload_supabase and args.supabase_dsn:
        upload_to_supabase(csv_path, args.supabase_dsn, max_rows=args.max_supabase_rows)


if __name__ == "__main__":
    main()
