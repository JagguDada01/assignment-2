"""Step 4: Embed chunks and queries using Sentence Transformers (SBERT)."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_SBERT_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def get_sbert_model(model_name: str = DEFAULT_SBERT_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    return SentenceTransformer(model_name)


def embed_texts(texts: Sequence[str], model_name: str = DEFAULT_SBERT_MODEL) -> np.ndarray:
    """Compute L2-normalized SBERT embeddings for a sequence of texts."""
    model = get_sbert_model(model_name)
    embeddings = model.encode(
        list(texts),
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def embed_query(query: str, model_name: str = DEFAULT_SBERT_MODEL) -> np.ndarray:
    """Compute a 1D L2-normalized SBERT embedding for a query string."""
    return embed_texts([query], model_name=model_name)[0]
