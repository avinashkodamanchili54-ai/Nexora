"""Unit tests for KCC cleaner, sentence-aware chunker, SQLite FTS5 DB, and hybrid RAG retrieval."""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.kcc_rag_service import KccRagService
from scripts.kcc_etl_and_rag import (
    build_sqlite_rag_db,
    chunk_qa_pair,
    clean_boilerplate,
    clean_kcc_row,
)


def test_clean_kcc_row_and_boilerplate() -> None:
    good = clean_kcc_row({
        "BlockName": "KANAI",
        "Category": "Cereals",
        "Crop": "Paddy (Dhan)",
        "StateName": "TAMILNADU",
        "year": "2023",
        "QueryText": "  Asking about Paddy\n Sowing season  ",
        "KccAns": "  Recommended ADT 43 and CO 51 varieties\n",
    })
    assert good == ("Asking about Paddy Sowing season", "Recommended ADT 43 and CO 51 varieties")
    assert clean_boilerplate(good[0]) == "Paddy Sowing season"

    assert clean_kcc_row({"QueryText": "NA", "KccAns": "Some valid answer"}) is None
    assert clean_kcc_row({"QueryText": "Valid paddy query?", "KccAns": "null"}) is None


def test_sentence_overlapping_chunker() -> None:
    long_ans = " ".join([f"Sentence {i} recommends balanced NPK and Tricyclazole spray." for i in range(1, 25)])
    chunks = chunk_qa_pair("Paddy blast control", long_ans, max_words=40, overlap_words=10)
    assert len(chunks) >= 3
    for ch in chunks:
        assert len(ch.split()) <= 50  # <= max_words (+ single boundary sentence/overlap tolerance)


def test_sqlite_chunk_rag_build_and_hybrid_search(tmp_path: Path) -> None:
    csv_path = tmp_path / "kcc_clean.csv"
    db_path = tmp_path / "kcc_rag.db"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query", "answer"])
        w.writerow(["Asking about how to control paddy blast disease?", "Spray Tricyclazole 75 WP at 0.6 g per litre of water. Repeat after 15 days if lesions spread."])
        w.writerow(["Brown spot fertilizer management in rice", "Apply balanced potash and foliar spray of Mancozeb 2.5 g per litre."])

    total = build_sqlite_rag_db(csv_path, db_path)
    assert total == 2

    conn = sqlite3.connect(str(db_path))
    chunk_cnt = conn.execute("SELECT COUNT(*) FROM kcc_chunks;").fetchone()[0]
    conn.close()
    assert chunk_cnt >= 2

    rag = KccRagService(db_path=db_path)
    assert rag.is_ready()
    hits = rag.search("paddy blast spray tricyclazole", top_k=2)
    assert len(hits) >= 1
    assert "Tricyclazole" in hits[0]["answer"]
    assert "score" in hits[0]
