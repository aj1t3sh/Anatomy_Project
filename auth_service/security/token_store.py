"""Token persistence and revocation helpers."""

from datetime import datetime
from typing import Optional
from pymongo.database import Database
from shared.schemas import utc_now


def store_refresh_token(
    db: Database,
    jti: str,
    user_id: str,
    expires_at: datetime,
) -> None:
    db["refresh_tokens"].insert_one(
        {
            "jti": jti,
            "user_id": user_id,
            "revoked": False,
            "expires_at": expires_at,
            "created_at": utc_now(),
        }
    )


def is_refresh_token_active(db: Database, jti: str, user_id: str) -> bool:
    doc = db["refresh_tokens"].find_one({"jti": jti, "user_id": user_id})
    if not doc:
        return False
    if doc.get("revoked", False):
        return False
    return True


def revoke_refresh_token(db: Database, jti: str) -> None:
    db["refresh_tokens"].update_one(
        {"jti": jti},
        {"$set": {"revoked": True, "revoked_at": utc_now()}},
    )


def revoke_all_user_tokens(db: Database, user_id: str, exclude_jti: Optional[str] = None) -> None:
    query = {"user_id": user_id, "revoked": False}
    if exclude_jti:
        query["jti"] = {"$ne": exclude_jti}
    db["refresh_tokens"].update_many(
        query,
        {"$set": {"revoked": True, "revoked_at": utc_now()}},
    )
