"""Sentence-Transformers dense embedding generator for Module 3 RAG."""

from typing import List, Optional
import numpy as np

from shared.config import get_settings
from shared.logging import setup_logging

logger = setup_logging("module_3.embeddings")


class EmbeddingService:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or get_settings().embedding_model_name
        self._model = None

    def _load(self):
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([query])[0]


_embedder: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    global _embedder
    if _embedder is None:
        _embedder = EmbeddingService()
    return _embedder
