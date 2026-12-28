"""Pydantic schemas for authentication, user management, and dashboard endpoints."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, EmailStr, Field

from shared.schemas import UserRole


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    role: UserRole = Field(default=UserRole.STUDENT)
    department: str = Field(default="Human Anatomy", max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=10)


class LogoutRequest(BaseModel):
    refresh_token: Optional[str] = None


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    department: Optional[str] = Field(default=None, max_length=120)


class RoleUpdateRequest(BaseModel):
    role: UserRole


class UserResponse(BaseModel):
    user_id: str
    email: EmailStr
    full_name: str
    role: UserRole
    department: str = "Human Anatomy"
    is_active: bool = True
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


class MessageResponse(BaseModel):
    message: str


class DashboardStatsResponse(BaseModel):
    role: UserRole
    summary: Dict[str, Any]
    score_trend: List[Dict[str, Any]] = Field(default_factory=list)
    weak_topics: List[Dict[str, Any]] = Field(default_factory=list)
    recent_assessments: List[Dict[str, Any]] = Field(default_factory=list)
    student_performance: List[Dict[str, Any]] = Field(default_factory=list)
    system_overview: Dict[str, Any] = Field(default_factory=dict)


class VivaHistoryResponse(BaseModel):
    items: List[Dict[str, Any]]
    total: int
    limit: int
    offset: int
