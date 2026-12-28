"""Pydantic schemas for Module 3 RAG ingestion, query, document management, and evaluation."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=4, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=15)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class RagSource(BaseModel):
    document: str
    section: str
    page: Optional[int] = None
    chunk_id: str
    source: Optional[str] = None
    license: Optional[str] = None
    similarity: Optional[float] = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    content: str
    similarity: Optional[float] = None


class RagQueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[RagSource] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    grounded: bool
    refused: bool = False
    general_note: Optional[str] = None


class RagIngestResponse(BaseModel):
    document_id: str
    document: str
    source: str
    license: str
    chunks_indexed: int
    chunk_size: int
    chunk_overlap: int


class RagEvaluateRequest(BaseModel):
    top_k: int = Field(default=5, ge=1, le=15)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
