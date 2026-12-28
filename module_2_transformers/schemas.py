"""Pydantic request and response schemas for Module 2 inference and reporting APIs."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EncoderPredictRequest(BaseModel):
    question: str = Field(..., min_length=4, max_length=1000)


class EncoderPredictResponse(BaseModel):
    question: str
    body_system: str
    body_system_confidence: float = Field(..., ge=0.0, le=1.0)
    difficulty: str
    difficulty_confidence: float = Field(..., ge=0.0, le=1.0)
    model_name: str = "AnatomyEncoderClassifier"


class DecoderGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=4, max_length=1000)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=15, ge=1, le=200)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    max_new_tokens: int = Field(default=24, ge=4, le=64)
    seed: Optional[int] = None


class DecoderGenerateResponse(BaseModel):
    prompt: str
    generated_question: str
    sampling_config: Dict[str, Any]
    model_name: str = "AnatomyDecoderLM"


class Seq2SeqSummarizeRequest(BaseModel):
    passage: str = Field(..., min_length=10, max_length=4000)
    max_new_tokens: int = Field(default=36, ge=8, le=80)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class Seq2SeqSummarizeResponse(BaseModel):
    passage: str
    revision_note: str
    model_name: str = "AnatomySeq2SeqTransformer"


class ModelsMetadataResponse(BaseModel):
    models: List[Dict[str, Any]]
