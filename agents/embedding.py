"""Sentence-Transformers embeddings.

Purpose: turn text chunks and queries into normalized vectors (cosine similarity via inner
product in FAISS). The model is loaded lazily and cached.
"""
import numpy as np

import config

_MODEL = None


class EmbeddingError(RuntimeError):
    pass


def get_model():
    global _MODEL
    if _MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer

            _MODEL = SentenceTransformer(config.EMBEDDING_MODEL)
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load embedding model '{config.EMBEDDING_MODEL}'. It is downloaded on first use, so an internet connection is needed once. Details: {exc}"
            ) from exc
    return _MODEL


def embed_texts(texts: list, batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype="float32")
    vecs = get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")
