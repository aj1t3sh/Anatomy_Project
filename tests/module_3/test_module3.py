"""Automated tests for Module 3 multi-format ingestion, chunking, retrieval, grounding, and refusal."""

import hashlib
import io
import json
import math
from pathlib import Path
from typing import List

from fastapi.testclient import TestClient
import pytest

from module_3_rag.chunking.chunker import chunk_records
from module_3_rag.embeddings.embedder import get_embedding_service
from module_3_rag.generation.generator import compute_evidence_confidence, get_rag_generator
from module_3_rag.ingestion.loaders import load_document_by_extension
from module_3_rag.main import app as m3_app
from module_3_rag.vector_store.chroma_store import ChromaVectorStore, get_vector_store
from shared.authentication import create_access_token
from shared.schemas import UserRole


class DeterministicTestEmbedder:
    """Fast bag-of-words hashed embedding (64-dim, unit-normalized) for offline unit tests."""

    def _vec(self, text: str) -> List[float]:
        vec = [0.0] * 64
        for tok in text.lower().replace(".", " ").replace(",", " ").split():
            if len(tok) < 3:
                continue
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % 64] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        return self._vec(query)


class FakeRagGenerator:
    def generate(self, question: str, chunks):
        return {
            "answer": f"Based on {chunks[0]['metadata']['section']}, {chunks[0]['content']}",
            "sufficient_evidence": True,
            "cited_chunk_ids": [chunks[0]["chunk_id"]],
        }


@pytest.fixture()
def admin_headers():
    tok, _, _ = create_access_token("usr_adm", "admin@med.edu", "Admin", UserRole.ADMIN)
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture()
def student_headers():
    tok, _, _ = create_access_token("usr_stu", "s@med.edu", "Student", UserRole.STUDENT)
    return {"Authorization": f"Bearer {tok}"}


def test_loaders_and_chunking_preserve_metadata():
    csv_bytes = b"term,section,definition,clinical_note\nMitral Valve,Cardiovascular,Prevents left AV backflow,Regurgitation murmur\n"
    recs = load_document_by_extension("glossary.csv", csv_bytes, "Anatomy Glossary", "Test Source", "CC BY 4.0")
    assert len(recs) == 1
    chunks = chunk_records(recs, document_id="doc_test", chunk_size=300, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["document"] == "Anatomy Glossary"
    assert chunks[0]["metadata"]["section"] == "Cardiovascular"

    html_bytes = b"<html><body><h1>Thorax</h1><p>The trachea conducts air to the lungs.</p></body></html>"
    html_recs = load_document_by_extension("page.html", html_bytes, "Web Notes", "Web", "CC BY 4.0")
    assert html_recs[0]["section"] == "Thorax"


def test_module3_ingest_query_grounding_and_refusal(tmp_path, mock_db, admin_headers, student_headers):
    store = ChromaVectorStore(
        collection_name="test_anatomy_rag",
        persist_dir=str(tmp_path / "chroma_test"),
        host="",
    )
    m3_app.dependency_overrides[get_embedding_service] = lambda: DeterministicTestEmbedder()
    m3_app.dependency_overrides[get_vector_store] = lambda: store
    m3_app.dependency_overrides[get_rag_generator] = lambda: FakeRagGenerator()

    try:
        client = TestClient(m3_app)

        # Student cannot ingest knowledge documents (403)
        denied = client.post(
            "/module3/ingest",
            data={"document": "Heart Notes"},
            files={"file": ("heart.txt", b"Mitral valve prevents backflow into left atrium.", "text/plain")},
            headers=student_headers,
        )
        assert denied.status_code == 403

        # Admin ingests text document
        content = (
            "## Heart Valves\n"
            "The mitral valve prevents backflow of oxygenated blood from the left ventricle into the left atrium "
            "during ventricular contraction. Chordae tendineae anchor the valve leaflets to papillary muscles."
        ).encode("utf-8")
        ingest = client.post(
            "/module3/ingest",
            data={
                "document": "Cardiovascular Anatomy",
                "source": "Test Textbook",
                "license_info": "CC BY 4.0",
                "chunk_size": "500",
                "chunk_overlap": "80",
            },
            files={"file": ("heart.txt", content, "text/plain")},
            headers=admin_headers,
        )
        assert ingest.status_code == 201, ingest.text
        doc_id = ingest.json()["document_id"]
        assert ingest.json()["chunks_indexed"] >= 1

        # Grounded in-scope query
        q_ok = client.post(
            "/module3/query",
            json={"question": "mitral valve prevents backflow left ventricle left atrium", "top_k": 3, "similarity_threshold": 0.25},
            headers=student_headers,
        )
        assert q_ok.status_code == 200, q_ok.text
        data = q_ok.json()
        assert data["grounded"] is True
        assert data["refused"] is False
        assert len(data["sources"]) >= 1
        assert len(data["retrieved_chunks"]) >= 1
        assert 0.0 <= data["confidence"] <= 1.0

        # Unsupported out-of-scope query must be refused
        q_refuse = client.post(
            "/module3/query",
            json={"question": "stock price kubernetes sourdough brazil championship", "top_k": 3, "similarity_threshold": 0.65},
            headers=student_headers,
        )
        assert q_refuse.status_code == 200
        rdata = q_refuse.json()
        assert rdata["grounded"] is False
        assert rdata["refused"] is True
        assert rdata["sources"] == []

        # List & delete
        docs_list = client.get("/module3/documents", headers=student_headers)
        assert docs_list.status_code == 200
        assert docs_list.json()["total_documents"] == 1

        deleted = client.delete(f"/module3/documents/{doc_id}", headers=admin_headers)
        assert deleted.status_code == 200
        assert store.count() == 0
    finally:
        m3_app.dependency_overrides.clear()


def test_evidence_confidence_is_deterministic():
    chunks = [{"chunk_id": "c1", "content": "The mitral valve prevents backflow.", "similarity": 0.85}]
    c1 = compute_evidence_confidence("function of the mitral valve", chunks)
    c2 = compute_evidence_confidence("function of the mitral valve", chunks)
    assert c1 == c2
    assert 0.5 < c1 <= 1.0
