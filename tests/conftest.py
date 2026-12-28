"""Shared pytest fixtures using mongomock for isolated, reproducible API tests."""

import os
import pytest
import mongomock

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-automated-tests-only-minimum-32chars")
os.environ.setdefault("ENVIRONMENT", "test")

from shared.config import get_settings
from shared.database import ensure_indexes, set_database_override


@pytest.fixture()
def mock_db():
    get_settings.cache_clear()
    client = mongomock.MongoClient()
    db = client["anatomy_viva_test_db"]
    ensure_indexes(db)
    set_database_override(db)
    yield db
    set_database_override(None)
    client.close()


@pytest.fixture()
def auth_client(mock_db):
    from fastapi.testclient import TestClient
    from auth_service.main import app

    return TestClient(app)


def make_user_and_token(client, email: str, password: str, full_name: str, role: str):
    resp = client.post(
        "/auth/register",
        json={
            "full_name": full_name,
            "email": email,
            "password": password,
            "role": role,
            "department": "Anatomy",
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return data["user"], data["access_token"], data["refresh_token"]
