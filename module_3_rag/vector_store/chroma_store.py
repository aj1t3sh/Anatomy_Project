"""Persistent ChromaDB vector store wrapper supporting both local persistence and Docker HTTP mode."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from shared.config import get_settings
from shared.logging import setup_logging

logger = setup_logging("module_3.chroma")


class ChromaVectorStore:
    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_dir: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
    ):
        settings = get_settings()
        self.collection_name = collection_name or settings.chroma_collection_name
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.host = host if host is not None else settings.chroma_host
        self.port = port or settings.chroma_port
        self._client = None
        self._collection = None

    def _get_client(self):
        if self._client is None:
            if self.host:
                logger.info("Connecting to ChromaDB server at %s:%s", self.host, self.port)
                self._client = chromadb.HttpClient(host=self.host, port=self.port)
            else:
                Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
                logger.info("Opening persistent local ChromaDB at %s", self.persist_dir)
                self._client = chromadb.PersistentClient(path=self.persist_dir)
        return self._client

    def _get_collection(self):
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def health_check(self) -> bool:
        try:
            self._get_client().heartbeat()
            return True
        except Exception as exc:
            logger.warning("ChromaDB health check failed: %s", exc)
            return False

    def upsert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> int:
        if not chunks:
            return 0
        collection = self._get_collection()
        collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["content"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
            embeddings=embeddings,
        )
        return len(chunks)

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        collection = self._get_collection()
        count = collection.count()
        if count == 0:
            return []
        res = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            page_raw = meta.get("page", -1)
            results.append(
                {
                    "chunk_id": meta.get("chunk_id", ""),
                    "content": doc,
                    "similarity": round(similarity, 4),
                    "metadata": {
                        "document_id": meta.get("document_id", ""),
                        "document": meta.get("document", "Unknown"),
                        "source": meta.get("source", "Unknown"),
                        "license": meta.get("license", ""),
                        "section": meta.get("section", "General"),
                        "page": int(page_raw) if isinstance(page_raw, (int, float)) and page_raw >= 0 else None,
                    },
                }
            )
        return results

    def delete_document(self, document_id: str) -> None:
        collection = self._get_collection()
        collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._get_collection().count()


_store: Optional[ChromaVectorStore] = None


def get_vector_store() -> ChromaVectorStore:
    global _store
    if _store is None:
        _store = ChromaVectorStore()
    return _store
