"""Core business logic for user authentication, RBAC management, and role-aware dashboards."""

from collections import Counter
from typing import Any, Dict, List, Optional
import uuid

from fastapi import HTTPException, status
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from auth_service.models.user_model import build_user_document, serialize_user
from auth_service.schemas.auth_schemas import (
    DashboardStatsResponse,
    LoginRequest,
    ProfileUpdateRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)
from auth_service.security.token_store import (
    is_refresh_token_active,
    revoke_all_user_tokens,
    revoke_refresh_token,
    store_refresh_token,
)
from shared.authentication import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from shared.config import get_settings
from shared.logging import setup_logging
from shared.schemas import TokenUser, UserRole, utc_now

logger = setup_logging("auth_service")


def _clean_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = {}
    for k, v in doc.items():
        if k == "_id":
            continue
        cleaned[k] = v.isoformat() if hasattr(v, "isoformat") else v
    return cleaned


def seed_default_admin(db: Database) -> None:
    settings = get_settings()
    if db["users"].find_one({"role": UserRole.ADMIN.value}):
        return
    if not settings.seed_admin_email or not settings.seed_admin_password:
        return
    user_doc = build_user_document(
        user_id=f"usr_{uuid.uuid4().hex[:12]}",
        email=settings.seed_admin_email,
        full_name=settings.seed_admin_name,
        password_hash=hash_password(settings.seed_admin_password),
        role=UserRole.ADMIN,
        department="Administration",
    )
    try:
        db["users"].insert_one(user_doc)
        logger.info("Seeded default admin account: %s", settings.seed_admin_email)
    except DuplicateKeyError:
        pass


def _issue_tokens(db: Database, user_doc: Dict[str, Any]) -> TokenResponse:
    settings = get_settings()
    role = UserRole(user_doc["role"])
    access_token, _, _ = create_access_token(
        user_id=user_doc["user_id"],
        email=user_doc["email"],
        full_name=user_doc["full_name"],
        role=role,
    )
    refresh_token, refresh_jti, refresh_exp = create_refresh_token(
        user_id=user_doc["user_id"],
        email=user_doc["email"],
        role=role,
    )
    store_refresh_token(db, refresh_jti, user_doc["user_id"], refresh_exp)
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.access_token_expire_minutes * 60,
        user=UserResponse(**serialize_user(user_doc)),
    )


def register_user(db: Database, req: RegisterRequest) -> TokenResponse:
    email = req.email.strip().lower()
    if db["users"].find_one({"email": email}):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    user_doc = build_user_document(
        user_id=f"usr_{uuid.uuid4().hex[:12]}",
        email=email,
        full_name=req.full_name,
        password_hash=hash_password(req.password),
        role=req.role,
        department=req.department,
    )
    try:
        db["users"].insert_one(user_doc)
    except DuplicateKeyError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email address already exists.",
        )

    db["system_logs"].insert_one(
        {
            "service": "auth_service",
            "event": "user_registered",
            "user_id": user_doc["user_id"],
            "role": user_doc["role"],
            "created_at": utc_now(),
        }
    )
    return _issue_tokens(db, user_doc)


def authenticate_user(db: Database, req: LoginRequest) -> TokenResponse:
    email = req.email.strip().lower()
    user_doc = db["users"].find_one({"email": email})
    if not user_doc or not verify_password(req.password, user_doc.get("password_hash", "")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user_doc.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been deactivated. Contact an administrator.",
        )
    return _issue_tokens(db, user_doc)


def refresh_user_tokens(db: Database, refresh_token: str) -> TokenResponse:
    payload = decode_token(refresh_token, expected_type="refresh")
    jti = payload["jti"]
    user_id = payload["sub"]

    if not is_refresh_token_active(db, jti, user_id):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has been revoked or is no longer valid.",
        )

    user_doc = db["users"].find_one({"user_id": user_id})
    if not user_doc or not user_doc.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or deactivated.",
        )

    revoke_refresh_token(db, jti)
    return _issue_tokens(db, user_doc)


def logout_user(db: Database, user: TokenUser, refresh_token: Optional[str] = None) -> None:
    if refresh_token:
        try:
            payload = decode_token(refresh_token, expected_type="refresh")
            if payload.get("sub") == user.user_id:
                revoke_refresh_token(db, payload["jti"])
        except HTTPException:
            pass
    else:
        revoke_all_user_tokens(db, user.user_id)


def get_user_profile(db: Database, user_id: str) -> UserResponse:
    doc = db["users"].find_one({"user_id": user_id})
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserResponse(**serialize_user(doc))


def update_user_profile(db: Database, user_id: str, req: ProfileUpdateRequest) -> UserResponse:
    updates: Dict[str, Any] = {"updated_at": utc_now()}
    if req.full_name is not None:
        updates["full_name"] = req.full_name.strip()
    if req.department is not None:
        updates["department"] = req.department.strip()

    doc = db["users"].find_one_and_update(
        {"user_id": user_id},
        {"$set": updates},
        return_document=True,
    )
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserResponse(**serialize_user(doc))


def list_users(db: Database, limit: int = 100, offset: int = 0) -> Dict[str, Any]:
    total = db["users"].count_documents({})
    docs = list(db["users"].find({}).sort("created_at", -1).skip(offset).limit(limit))
    return {"items": [serialize_user(d) for d in docs], "total": total, "limit": limit, "offset": offset}


def update_user_role(db: Database, target_user_id: str, role: UserRole) -> UserResponse:
    doc = db["users"].find_one_and_update(
        {"user_id": target_user_id},
        {"$set": {"role": role.value, "updated_at": utc_now()}},
        return_document=True,
    )
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserResponse(**serialize_user(doc))


def delete_user_account(db: Database, target_user_id: str, actor: TokenUser) -> None:
    if target_user_id == actor.user_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot delete their own active account.",
        )
    result = db["users"].delete_one({"user_id": target_user_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    revoke_all_user_tokens(db, target_user_id)


def get_viva_history(
    db: Database,
    current_user: TokenUser,
    student_id: Optional[str] = None,
    modality: Optional[str] = None,
    limit: int = 25,
    offset: int = 0,
) -> Dict[str, Any]:
    query: Dict[str, Any] = {}
    if current_user.role == UserRole.STUDENT:
        query["user_id"] = current_user.user_id
    elif student_id:
        query["user_id"] = student_id
    if modality:
        query["modality"] = modality

    total = db["viva_sessions"].count_documents(query)
    docs = list(db["viva_sessions"].find(query).sort("created_at", -1).skip(offset).limit(limit))
    return {"items": [_clean_doc(d) for d in docs], "total": total, "limit": limit, "offset": offset}


def _collect_weak_topics(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counter: Counter = Counter()
    for doc in docs:
        for item in doc.get("missing_points", []) or []:
            text = str(item).strip()
            if text:
                counter[text] += 1
        for label in doc.get("incorrect_labels", []) or []:
            text = str(label).strip()
            if text:
                counter[f"Label: {text}"] += 1
    return [{"topic": k, "count": v} for k, v in counter.most_common(6)]


def get_dashboard_stats(db: Database, current_user: TokenUser) -> DashboardStatsResponse:
    if current_user.role == UserRole.STUDENT:
        sessions = list(
            db["viva_sessions"].find({"user_id": current_user.user_id}).sort("created_at", -1)
        )
        scored = [float(s["score"]) for s in sessions if s.get("score") is not None]
        avg_score = round(sum(scored) / len(scored), 1) if scored else 0.0
        diagrams_count = db["diagram_submissions"].count_documents({"user_id": current_user.user_id})
        audio_count = db["viva_answers"].count_documents({"user_id": current_user.user_id})
        video_count = db["video_analyses"].count_documents({"user_id": current_user.user_id})

        trend = [
            {
                "date": s["created_at"].strftime("%b %d") if hasattr(s.get("created_at"), "strftime") else "",
                "score": float(s["score"]),
                "modality": s.get("modality", "unknown"),
            }
            for s in reversed(sessions[:15])
            if s.get("score") is not None
        ]
        return DashboardStatsResponse(
            role=current_user.role,
            summary={
                "total_sessions": len(sessions),
                "average_score": avg_score,
                "audio_assessments": audio_count,
                "diagram_evaluations": diagrams_count,
                "video_analyses": video_count,
            },
            score_trend=trend,
            weak_topics=_collect_weak_topics(sessions),
            recent_assessments=[_clean_doc(s) for s in sessions[:8]],
        )

    if current_user.role == UserRole.PROFESSOR:
        sessions = list(db["viva_sessions"].find({}).sort("created_at", -1).limit(200))
        students = list(db["users"].find({"role": UserRole.STUDENT.value}))
        student_map = {s["user_id"]: s for s in students}
        scored = [float(s["score"]) for s in sessions if s.get("score") is not None]

        per_student: Dict[str, List[float]] = {}
        per_student_counts: Counter = Counter()
        for s in sessions:
            uid = s.get("user_id", "")
            per_student_counts[uid] += 1
            if s.get("score") is not None:
                per_student.setdefault(uid, []).append(float(s["score"]))

        student_rows = []
        for uid, sdoc in student_map.items():
            scores = per_student.get(uid, [])
            student_rows.append(
                {
                    "user_id": uid,
                    "full_name": sdoc["full_name"],
                    "email": sdoc["email"],
                    "total_sessions": per_student_counts.get(uid, 0),
                    "average_score": round(sum(scores) / len(scores), 1) if scores else 0.0,
                }
            )
        student_rows.sort(key=lambda r: r["average_score"], reverse=True)

        trend = [
            {
                "date": s["created_at"].strftime("%b %d") if hasattr(s.get("created_at"), "strftime") else "",
                "score": float(s["score"]),
                "modality": s.get("modality", "unknown"),
            }
            for s in reversed(sessions[:20])
            if s.get("score") is not None
        ]
        return DashboardStatsResponse(
            role=current_user.role,
            summary={
                "total_students": len(students),
                "total_sessions": len(sessions),
                "average_score": round(sum(scored) / len(scored), 1) if scored else 0.0,
                "diagram_evaluations": db["diagram_submissions"].count_documents({}),
                "audio_assessments": db["viva_answers"].count_documents({}),
            },
            score_trend=trend,
            weak_topics=_collect_weak_topics(sessions),
            recent_assessments=[_clean_doc(s) for s in sessions[:10]],
            student_performance=student_rows,
        )

    # Admin view
    total_users = db["users"].count_documents({})
    students_count = db["users"].count_documents({"role": UserRole.STUDENT.value})
    professors_count = db["users"].count_documents({"role": UserRole.PROFESSOR.value})
    admins_count = db["users"].count_documents({"role": UserRole.ADMIN.value})
    sessions_count = db["viva_sessions"].count_documents({})
    kb_docs = db["knowledge_documents"].count_documents({})
    recent_logs = [_clean_doc(l) for l in db["system_logs"].find({}).sort("created_at", -1).limit(10)]

    return DashboardStatsResponse(
        role=current_user.role,
        summary={
            "total_users": total_users,
            "students": students_count,
            "professors": professors_count,
            "admins": admins_count,
            "total_sessions": sessions_count,
            "knowledge_documents": kb_docs,
        },
        system_overview={
            "diagram_submissions": db["diagram_submissions"].count_documents({}),
            "audio_assessments": db["viva_answers"].count_documents({}),
            "video_analyses": db["video_analyses"].count_documents({}),
            "recent_logs": recent_logs,
        },
    )
