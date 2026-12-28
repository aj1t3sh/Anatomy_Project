"""Pydantic request and response schemas for all four Module 1 modalities."""

import re
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class TextQuestionRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000)
    organ_system: Optional[str] = Field(default=None, max_length=100)


class TextAnatomyResponse(BaseModel):
    explanation: str = Field(..., min_length=10)
    functions: List[str] = Field(default_factory=list)
    relations: List[str] = Field(default_factory=list)
    clinical_note: str = Field(..., min_length=5)


class AudioVivaResponse(BaseModel):
    transcript: str
    accuracy_score: float = Field(..., ge=0, le=100)
    missing_points: List[str] = Field(default_factory=list)
    terminology_errors: List[str] = Field(default_factory=list)


_TIMESTAMP_RE = re.compile(r"^(\d{1,2}:)?\d{2}:\d{2}$")


class VideoMCQ(BaseModel):
    question: str = Field(..., min_length=5)
    options: List[str] = Field(..., min_length=2, max_length=6)
    answer: str = Field(..., min_length=1)
    timestamp: str = Field(...)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: str) -> str:
        val = value.strip()
        if not _TIMESTAMP_RE.match(val):
            raise ValueError(f"Invalid video timestamp format '{value}'. Expected MM:SS or HH:MM:SS.")
        parts = [int(p) for p in val.split(":")]
        if parts[-1] >= 60 or (len(parts) >= 2 and parts[-2] >= 60):
            raise ValueError(f"Timestamp seconds/minutes out of range in '{value}'.")
        return val


class VideoAnalysisResponse(BaseModel):
    summary: str = Field(..., min_length=10)
    mcqs: List[VideoMCQ] = Field(default_factory=list)


class DiagramLabelEvaluation(BaseModel):
    text: str
    correct: bool
    expected: str
    note: Optional[str] = None


class ImageDiagramResponse(BaseModel):
    labels: List[DiagramLabelEvaluation] = Field(default_factory=list)
    overall_score: float = Field(..., ge=0, le=100)
    missing_labels: List[str] = Field(default_factory=list)
    unreadable_labels: List[str] = Field(default_factory=list)
