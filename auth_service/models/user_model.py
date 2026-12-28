"""MongoDB document helpers for auth_service."""

from typing import Any, Dict
from shared.schemas import UserRole, utc_now


def build_user_document(
    user_id: str,
    email: str,
    full_name: str,
    password_hash: str,
    role: UserRole = UserRole.STUDENT,
    department: str = "Human Anatomy",
) -> Dict[str, Any]:
    now = utc_now()
    return {
        "user_id": user_id,
        "email": email.strip().lower(),
        "full_name": full_name.strip(),
        "password_hash": password_hash,
        "role": role.value,
        "department": department.strip(),
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }


def serialize_user(doc: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "user_id": doc["user_id"],
        "email": doc["email"],
        "full_name": doc["full_name"],
        "role": doc["role"],
        "department": doc.get("department", "Human Anatomy"),
        "is_active": doc.get("is_active", True),
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
    }
