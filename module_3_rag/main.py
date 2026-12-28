"""FastAPI entry point for Module 3: Anatomy Retrieval-Augmented Generation (RAG)."""

import json
from pathlib import Path
from typing import Optional
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from module_3_rag.chunking.chunker import chunk_records
from module_3_rag.embeddings.embedder import EmbeddingService, get_embedding_service
from module_3_rag.evaluation.evaluate_rag import evaluate_rag_pipeline
from module_3_rag.generation.generator import (
    RagGenerator,
    build_grounded_response,
    get_rag_generator,
)
from module_3_rag.ingestion.loaders import load_document_by_extension
from module_3_rag.retrieval.retriever import retrieve_relevant_chunks
from module_3_rag.schemas import (
    RagEvaluateRequest,
    RagIngestResponse,
    RagQueryRequest,
    RagQueryResponse,
)
from module_3_rag.vector_store.chroma_store import ChromaVectorStore, get_vector_store
from shared.config import get_settings
from shared.database import check_database_health, get_database
from shared.dependencies import get_current_user, register_exception_handlers, require_roles
from shared.schemas import HealthResponse, TokenUser, UserRole, utc_now

SERVICE_NAME = "module_3_rag"

app = FastAPI(
    title="Anatomy – AI Viva Examiner | Module 3 (Anatomy RAG)",
    description="Multi-format textbook ingestion, persistent ChromaDB vector search, grounded Gemini generation, and refusal enforcement.",
    version="1.0.0",
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app, SERVICE_NAME)


def _serialize_doc(doc: dict) -> dict:
    out = {}
    for k, v in doc.items():
        if k == "_id":
            continue
        out[k] = v.isoformat() if hasattr(v, "isoformat") else v
    return out


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health(store: ChromaVectorStore = Depends(get_vector_store)):
    chroma_ok = store.health_check()
    return HealthResponse(
        status="healthy" if chroma_ok else "degraded",
        service=SERVICE_NAME,
        details={
            "chromadb_connected": chroma_ok,
            "mongodb_connected": check_database_health(),
            "embedding_model": get_settings().embedding_model_name,
            "gemini_configured": get_settings().gemini_configured,
            "indexed_chunks": store.count() if chroma_ok else 0,
        },
    )


@app.post("/module3/ingest", response_model=RagIngestResponse, status_code=status.HTTP_201_CREATED, tags=["Ingestion"])
async def ingest_document(
    file: UploadFile = File(...),
    document: str = Form(...),
    source: str = Form(default="Educational Anatomy Reference"),
    license_info: str = Form(default="CC BY 4.0"),
    chunk_size: int = Form(default=600, ge=150, le=2000),
    chunk_overlap: int = Form(default=100, ge=0, le=500),
    current_user: TokenUser = Depends(require_roles([UserRole.ADMIN, UserRole.PROFESSOR])),
    embedder: EmbeddingService = Depends(get_embedding_service),
    store: ChromaVectorStore = Depends(get_vector_store),
):
    s = get_settings()
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded document is empty.")
    if len(data) > s.max_document_size_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Document exceeds {s.max_document_size_mb} MB limit.")

    try:
        raw_records = load_document_by_extension(
            filename=file.filename or "document.txt",
            data=data,
            document=document.strip(),
            source=source.strip(),
            license_info=license_info.strip(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not raw_records:
        raise HTTPException(status_code=400, detail="No readable text could be extracted from the uploaded file.")

    document_id = f"doc_{uuid.uuid4().hex[:10]}"
    chunks = chunk_records(raw_records, document_id=document_id, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = embedder.embed_texts([c["content"] for c in chunks])
    indexed = store.upsert_chunks(chunks, embeddings)

    db = get_database()
    db["knowledge_documents"].insert_one(
        {
            "document_id": document_id,
            "document": document.strip(),
            "filename": file.filename or "document.txt",
            "source": source.strip(),
            "license": license_info.strip(),
            "chunks_indexed": indexed,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "uploaded_by": current_user.user_id,
            "created_at": utc_now(),
        }
    )

    return RagIngestResponse(
        document_id=document_id,
        document=document.strip(),
        source=source.strip(),
        license=license_info.strip(),
        chunks_indexed=indexed,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


@app.post("/module3/query", response_model=RagQueryResponse, tags=["RAG"])
def query_rag(
    payload: RagQueryRequest,
    current_user: TokenUser = Depends(get_current_user),
    embedder: EmbeddingService = Depends(get_embedding_service),
    store: ChromaVectorStore = Depends(get_vector_store),
    generator: RagGenerator = Depends(get_rag_generator),
):
    chunks = retrieve_relevant_chunks(
        question=payload.question,
        embedder=embedder,
        vector_store=store,
        top_k=payload.top_k,
    )
    result = build_grounded_response(
        question=payload.question,
        retrieved_chunks=chunks,
        generator=generator,
        similarity_threshold=payload.similarity_threshold,
    )
    db = get_database()
    db["viva_sessions"].insert_one(
        {
            "session_id": f"sess_{uuid.uuid4().hex[:12]}",
            "user_id": current_user.user_id,
            "user_name": current_user.full_name,
            "modality": "rag",
            "prompt": payload.question.strip(),
            "score": round(result["confidence"] * 100, 1) if result["grounded"] else 0.0,
            "grounded": result["grounded"],
            "response": result,
            "created_at": utc_now(),
        }
    )
    return result


@app.get("/module3/documents", tags=["Documents"])
def list_documents(
    _: TokenUser = Depends(get_current_user),
    store: ChromaVectorStore = Depends(get_vector_store),
):
    db = get_database()
    docs = [_serialize_doc(d) for d in db["knowledge_documents"].find({}).sort("created_at", -1)]
    return {"documents": docs, "total_documents": len(docs), "total_chunks_in_chroma": store.count()}


@app.delete("/module3/documents/{document_id}", tags=["Documents"])
def delete_document(
    document_id: str,
    _: TokenUser = Depends(require_roles([UserRole.ADMIN, UserRole.PROFESSOR])),
    store: ChromaVectorStore = Depends(get_vector_store),
):
    db = get_database()
    existing = db["knowledge_documents"].find_one({"document_id": document_id})
    if not existing:
        raise HTTPException(status_code=404, detail="Knowledge document not found.")
    store.delete_document(document_id)
    db["knowledge_documents"].delete_one({"document_id": document_id})
    return {"message": f"Deleted document '{document_id}' and its embeddings from ChromaDB."}


@app.post("/module3/evaluate", tags=["Evaluation"])
def run_evaluation(
    payload: RagEvaluateRequest = RagEvaluateRequest(),
    _: TokenUser = Depends(get_current_user),
    embedder: EmbeddingService = Depends(get_embedding_service),
    store: ChromaVectorStore = Depends(get_vector_store),
):
    return evaluate_rag_pipeline(
        embedder=embedder,
        vector_store=store,
        top_k=payload.top_k,
        similarity_threshold=payload.similarity_threshold,
    )


@app.get("/module3/evaluation/latest", tags=["Evaluation"])
def get_latest_evaluation(_: TokenUser = Depends(get_current_user)):
    report_path = Path("module_3_rag/evaluation/evaluation_report.json")
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="No RAG evaluation report found yet. Run POST /module3/evaluate.")
    return json.loads(report_path.read_text(encoding="utf-8"))
