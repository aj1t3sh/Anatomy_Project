"""Shared Pydantic schemas, enums, and standardized error responses."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UserRole(str, Enum):
    STUDENT = "student"
    PROFESSOR = "professor"
    ADMIN = "admin"


class ErrorResponse(BaseModel):
    error: str
    detail: str
    status_code: int
    service: Optional[str] = None
    timestamp: datetime = Field(default_factory=utc_now)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str = "1.0.0"
    timestamp: datetime = Field(default_factory=utc_now)
    details: Dict[str, Any] = Field(default_factory=dict)


class TokenUser(BaseModel):
    user_id: str
    email: str
    full_name: str
    role: UserRole
    jti: Optional[str] = None


class PaginatedResponse(BaseModel):
    items: List[Dict[str, Any]]
    total: int
    limit: int
    offset: int
