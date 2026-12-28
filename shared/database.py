"""Shared MongoDB database connection, collections, and index initialization."""

from typing import Optional
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from shared.config import get_settings
from shared.logging import setup_logging

logger = setup_logging("shared.database")

_client: Optional[MongoClient] = None
_db: Optional[Database] = None


COLLECTION_NAMES = [
    "users",
    "refresh_tokens",
    "viva_sessions",
    "viva_answers",
    "diagram_submissions",
    "video_analyses",
    "student_performance",
    "knowledge_documents",
    "system_logs",
]


def get_client() -> MongoClient:
    global _client
    if _client is None:
        settings = get_settings()
        _client = MongoClient(
            settings.mongo_uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            tz_aware=True,
        )
    return _client


def get_database() -> Database:
    global _db
    if _db is None:
        settings = get_settings()
        _db = get_client()[settings.mongo_db_name]
    return _db


def set_database_override(db: Optional[Database]) -> None:
    """Allow automated tests to inject an isolated test database (e.g. mongomock)."""
    global _db
    _db = db


def close_database() -> None:
    global _client, _db
    if _client is not None:
        _client.close()
    _client = None
    _db = None


def check_database_health() -> bool:
    try:
        db = get_database()
        db.command("ping")
        return True
    except Exception as exc:
        logger.warning("MongoDB health check failed: %s", exc)
        return False


def ensure_indexes(db: Optional[Database] = None) -> None:
    """Create indexes required for uniqueness, ownership queries, and reporting."""
    target = db if db is not None else get_database()
    try:
        target["users"].create_index([("email", ASCENDING)], unique=True)
        target["users"].create_index([("role", ASCENDING)])

        target["refresh_tokens"].create_index([("jti", ASCENDING)], unique=True)
        target["refresh_tokens"].create_index([("user_id", ASCENDING)])
        target["refresh_tokens"].create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)

        target["viva_sessions"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
        target["viva_sessions"].create_index([("modality", ASCENDING)])

        target["viva_answers"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
        target["viva_answers"].create_index([("session_id", ASCENDING)])

        target["diagram_submissions"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
        target["video_analyses"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])

        target["student_performance"].create_index([("user_id", ASCENDING)], unique=True)

        target["knowledge_documents"].create_index([("document_id", ASCENDING)], unique=True)
        target["knowledge_documents"].create_index([("source", ASCENDING)])

        target["system_logs"].create_index([("created_at", DESCENDING)])
        target["system_logs"].create_index([("service", ASCENDING)])
        logger.info("MongoDB indexes ensured successfully.")
    except PyMongoError as exc:
        logger.warning("Could not ensure all MongoDB indexes: %s", exc)
