"""
Shared Multilingual Sentence-Transformer Embedder.
Provides one thread-safe cached instance of `paraphrase-multilingual-MiniLM-L12-v2`
reused across both Multilingual Extractive (TextRank) and ChromaDB RAG indexing.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Dict

import torch

from src.config import RAG_EMBEDDING_MODEL

logger = logging.getLogger("brevora.embeddings")

_EMBEDDER_LOCK = threading.Lock()
_EMBEDDERS: Dict[str, Any] = {}


def get_multilingual_embedder(model_name: str = RAG_EMBEDDING_MODEL) -> Any:
    """Load once and return the cached SentenceTransformer embedder keyed by model name."""
    with _EMBEDDER_LOCK:
        cached = _EMBEDDERS.get(model_name)
        if cached is not None:
            return cached

        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading shared multilingual embedder '%s' on device=%s...", model_name, device)
        try:
            embedder = SentenceTransformer(model_name, device=device, local_files_only=True)
        except Exception:
            embedder = SentenceTransformer(model_name, device=device)
        _EMBEDDERS[model_name] = embedder
        return embedder
