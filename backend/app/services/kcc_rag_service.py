"""
High-accuracy Kisan Call Center (KCC) Hybrid Semantic + Lexical RAG service for Nexora.

- If FAISS vector index (`kcc_vectors.faiss` + `.ids.npy` + `sentence-transformers`) is present:
  Runs true multilingual semantic search (`intfloat/multilingual-e5-small`, IndexFlatIP)
  blended with SQLite FTS5 BM25 via Reciprocal Rank Fusion (RRF) + qa_id deduplication.
- Otherwise:
  Runs weighted SQLite FTS5 BM25 + TF-IDF (1,2)-gram cosine reranking.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from app.config import DATA_DIR

DEFAULT_KCC_DB = DATA_DIR / "kcc_rag.db"
DEFAULT_FAISS_INDEX = DATA_DIR / "kcc_vectors.faiss"
_TOKEN_RE = re.compile(r"[0-9A-Za-z\u0900-\u0D7F]+")


class KccRagService:
    """Hybrid retriever (Dense FAISS E5 + FTS5 BM25 with TF-IDF fallback)."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        faiss_path: Optional[Path] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_KCC_DB
        if faiss_path is not None:
            self.faiss_path = Path(faiss_path)
        elif db_path is not None:
            self.faiss_path = self.db_path.parent / "kcc_vectors.faiss"
        else:
            self.faiss_path = DEFAULT_FAISS_INDEX
        self._faiss_index = None
        self._faiss_ids = None
        self._embed_model = None
        self._faiss_init_attempted = False

    def is_ready(self) -> bool:
        return self.db_path.exists() and self.db_path.stat().st_size > 0

    def _has_chunks_table(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='kcc_chunks_fts';"
        ).fetchone()
        return row is not None

    def _ensure_faiss(self) -> bool:
        if self._faiss_index is not None:
            return True
        if self._faiss_init_attempted:
            return False
        self._faiss_init_attempted = True
        ids_path = self.faiss_path.with_suffix(".ids.npy")
        meta_path = self.faiss_path.with_suffix(".meta.json")
        if not (self.faiss_path.exists() and ids_path.exists()):
            return False
        try:
            import os
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            import numpy as np
            from sentence_transformers import SentenceTransformer
            import faiss
            faiss.omp_set_num_threads(1)

            model_name = "intfloat/multilingual-e5-small"
            if meta_path.exists():
                model_name = json.loads(meta_path.read_text()).get("embedding_model", model_name)
            self._faiss_index = faiss.read_index(str(self.faiss_path))
            self._faiss_ids = np.load(str(ids_path))
            self._embed_model = SentenceTransformer(model_name, device="cpu")
            return True
        except Exception:
            return False

    def search(self, question: str, top_k: int = 3) -> List[Dict[str, str]]:
        if not self.is_ready():
            return []

        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            use_chunks = self._has_chunks_table(conn)

            # Fast path 1: True Hybrid Semantic FAISS + FTS5 BM25 (RRF fusion)
            if use_chunks and self._ensure_faiss():
                q_vec = self._embed_model.encode(
                    [f"query: {question}"],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype("float32")
                scores, idxs = self._faiss_index.search(q_vec, 25)
                rrf: Dict[int, float] = {}
                for rank_i, (fa_idx, sim) in enumerate(zip(idxs[0], scores[0])):
                    if fa_idx < 0 or fa_idx >= len(self._faiss_ids):
                        continue
                    cid = int(self._faiss_ids[fa_idx])
                    rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60.0 + rank_i + 1) + 0.35 * float(sim)

                tokens = [t for t in _TOKEN_RE.findall(question.lower()) if len(t) >= 2]
                if tokens:
                    or_q = " OR ".join(f'"{t}"' for t in tokens[:10])
                    bm_rows = conn.execute(
                        """
                        SELECT c.id
                        FROM kcc_chunks_fts
                        JOIN kcc_chunks c ON c.id = kcc_chunks_fts.rowid
                        WHERE kcc_chunks_fts MATCH ?
                        ORDER BY bm25(kcc_chunks_fts, 2.5, 1.0)
                        LIMIT 20;
                        """,
                        (or_q,),
                    ).fetchall()
                    for rank_b, r in enumerate(bm_rows):
                        cid = int(r["id"])
                        rrf[cid] = rrf.get(cid, 0.0) + 0.65 / (60.0 + rank_b + 1)

                ordered_cids = [cid for cid, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]
                if ordered_cids:
                    placeholders = ",".join("?" for _ in ordered_cids[:40])
                    row_map = {
                        int(r["id"]): r
                        for r in conn.execute(
                            f"SELECT id, qa_id, query, chunk_text FROM kcc_chunks WHERE id IN ({placeholders});",
                            ordered_cids[:40],
                        ).fetchall()
                    }
                    results: List[Dict[str, str]] = []
                    seen_qa: set[int] = set()
                    for cid in ordered_cids:
                        r = row_map.get(cid)
                        if r is None or int(r["qa_id"]) in seen_qa:
                            continue
                        seen_qa.add(int(r["qa_id"]))
                        results.append(
                            {
                                "query": r["query"],
                                "answer": r["chunk_text"],
                                "score": round(float(rrf[cid]), 4),
                            }
                        )
                        if len(results) >= int(top_k):
                            break
                    if results:
                        return results

            # Fallback path 2: Weighted FTS5 BM25 + TF-IDF (1,2)-gram reranker
            tokens = [t for t in _TOKEN_RE.findall(question.lower()) if len(t) >= 2]
            if not tokens:
                return []

            candidates: List[sqlite3.Row] = []
            if use_chunks:
                and_q = " AND ".join(f'"{t}"' for t in tokens[:5])
                or_q = " OR ".join(f'"{t}"' for t in tokens[:10])
                for fts_q in (and_q, or_q):
                    if len(candidates) >= 15:
                        break
                    rows = conn.execute(
                        """
                        SELECT c.qa_id, c.query, c.chunk_text AS answer,
                               bm25(kcc_chunks_fts, 2.5, 1.0) AS rank
                        FROM kcc_chunks_fts
                        JOIN kcc_chunks c ON c.id = kcc_chunks_fts.rowid
                        WHERE kcc_chunks_fts MATCH ?
                        ORDER BY rank
                        LIMIT 30;
                        """,
                        (fts_q,),
                    ).fetchall()
                    seen_keys = {(r["qa_id"], r["answer"]) for r in candidates}
                    for r in rows:
                        key = (r["qa_id"], r["answer"])
                        if key not in seen_keys:
                            seen_keys.add(key)
                            candidates.append(r)
            else:
                or_q = " OR ".join(f'"{t}"' for t in tokens[:10])
                candidates = conn.execute(
                    """
                    SELECT q.id AS qa_id, q.query, q.answer, bm25(kcc_qa_fts) AS rank
                    FROM kcc_qa_fts
                    JOIN kcc_qa q ON q.id = kcc_qa_fts.rowid
                    WHERE kcc_qa_fts MATCH ?
                    ORDER BY rank
                    LIMIT 30;
                    """,
                    (or_q,),
                ).fetchall()

            if not candidates:
                return []

            docs = [f"{r['query']} | {r['answer']}" for r in candidates]
            vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            mat = vec.fit_transform([question] + docs)
            sims = linear_kernel(mat[0:1], mat[1:]).flatten()

            bm25_vals = [float(r["rank"]) for r in candidates]
            min_b, max_b = min(bm25_vals), max(bm25_vals)
            span_b = (max_b - min_b) if max_b > min_b else 1.0

            scored = []
            for idx, r in enumerate(candidates):
                bm25_norm = 1.0 - ((float(r["rank"]) - min_b) / span_b)
                score = 0.65 * float(sims[idx]) + 0.35 * bm25_norm
                scored.append((score, r))
            scored.sort(key=lambda x: x[0], reverse=True)

            results = []
            seen_qa = set()
            for score, r in scored:
                qa_id = int(r["qa_id"])
                if qa_id in seen_qa:
                    continue
                seen_qa.add(qa_id)
                results.append(
                    {
                        "query": r["query"],
                        "answer": r["answer"],
                        "score": round(float(score), 4),
                    }
                )
                if len(results) >= int(top_k):
                    break
            return results
        except sqlite3.Error:
            return []
        finally:
            conn.close()


kcc_rag_service = KccRagService()
