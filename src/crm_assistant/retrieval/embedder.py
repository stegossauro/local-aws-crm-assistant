"""Local sentence embeddings.

BAAI/bge-small-en-v1.5: 384 dimensions, ~130MB, strong on retrieval benchmarks
for its size. Chosen over a larger model because retrieval quality here is
dominated by chunking and fusion, not by embedding capacity -- and a small model
keeps a cold start on a reviewer's laptop measured in seconds.

The weights download once from HuggingFace and are then cached on disk; queries
never touch the network. That download is setup-time, like `ollama pull`, and
does not make this a "hosted API" -- no inference leaves the machine.
"""

from __future__ import annotations

import threading

import numpy as np
from sentence_transformers import SentenceTransformer

from crm_assistant.logging import get_logger

log = get_logger(__name__)

# BGE models are trained with an asymmetric prefix: queries get an instruction,
# documents do not. Skipping this measurably degrades retrieval.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_models: dict[str, SentenceTransformer] = {}
_lock = threading.Lock()


class Embedder:
    """Thin cached wrapper. Loading the model twice would waste ~130MB of RAM
    and several seconds, and the API server encodes on every request."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @property
    def model(self) -> SentenceTransformer:
        if self.model_name not in _models:
            with _lock:
                if self.model_name not in _models:
                    log.info("loading_embedding_model", model=self.model_name)
                    _models[self.model_name] = SentenceTransformer(self.model_name)
        return _models[self.model_name]

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Return L2-normalised float32 vectors (so inner product == cosine)."""
        payload = [QUERY_PREFIX + t for t in texts] if is_query else texts
        vectors = self.model.encode(
            payload,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(payload) > 256,
        )
        return np.asarray(vectors, dtype=np.float32)

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension() or 384)
