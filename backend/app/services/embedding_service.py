"""One embedding model for every collection.

Vectors can only be compared when the same model made them. What the text came from (CSV or PDF)
does not matter. Changing MODEL_NAME means rebuilding the call-centre vectors AND the knowledge base.
"""

import logging
import os
import threading
from functools import lru_cache
from typing import List, Optional

import numpy as np

log = logging.getLogger("rag")

MODEL_NAME = os.getenv("NEXORA_EMBED_MODEL", "intfloat/multilingual-e5-small")
DEVICE = os.getenv("NEXORA_EMBED_DEVICE", "cpu")  # "cuda" for the Kaggle build


class EmbeddingService:
    def __init__(self) -> None:
        self._model = None
        self._failed = False
        self._lock = threading.Lock()
        self._query = lru_cache(maxsize=512)(self._encode_query)

    def _load(self):
        with self._lock:
            if self._model is None and not self._failed:
                try:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    torch.set_num_threads(2)  # the API shares this machine with the vision models
                    try:
                        self._model = SentenceTransformer(MODEL_NAME, device=DEVICE, local_files_only=True)
                    except Exception:  # first run on a new machine: fetch it once
                        self._model = SentenceTransformer(MODEL_NAME, device=DEVICE)
                except Exception as exc:
                    self._failed = True
                    log.error("Embedding model unavailable, search is keyword only: %s", exc)
        return self._model

    def dimension(self) -> int:
        return int(self._load().encode("x").shape[0])

    def _encode_query(self, text: str) -> Optional[np.ndarray]:
        model = self._load()
        if model is None:
            return None
        with self._lock:
            return model.encode(f"query: {text}", normalize_embeddings=True, show_progress_bar=False).astype("float32")

    def query(self, text: str) -> Optional[np.ndarray]:
        """None when the model cannot be loaded. The caller then searches by keyword only."""
        return self._query(" ".join(text.split()))

    def passages(self, texts: List[str]) -> np.ndarray:
        model = self._load()
        if model is None:
            raise RuntimeError("The embedding model is not available")
        return model.encode(
            [f"passage: {t}" for t in texts], batch_size=128 if DEVICE == "cuda" else 16, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")


embedding_service = EmbeddingService()
