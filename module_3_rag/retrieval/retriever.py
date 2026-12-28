"""Semantic similarity retriever over ChromaDB using Sentence-Transformers."""

from typing import Any, Dict, List
from module_3_rag.embeddings.embedder import EmbeddingService
from module_3_rag.vector_store.chroma_store import ChromaVectorStore


def retrieve_relevant_chunks(
    question: str,
    embedder: EmbeddingService,
    vector_store: ChromaVectorStore,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    query_vec = embedder.embed_query(question.strip())
    return vector_store.query(query_embedding=query_vec, top_k=top_k)
