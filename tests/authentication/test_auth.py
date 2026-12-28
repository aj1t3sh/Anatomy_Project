"""Automated tests for registration, login, JWT validation, refresh, logout, and RBAC."""

from datetime import datetime, timedelta, timezone
import jwt

from shared.config import get_settings
from tests.conftest import make_user_and_token


def test_register_login_and_me(auth_client):
    user, access_token, refresh_token = make_user_and_token(
        auth_client,
        email="alice@med.edu",
        password="StrongPassword!123",
        full_name="Alice Student",
        role="student",
    )
    assert user["email"] == "alice@med.edu"
    assert user["role"] == "student"

    dup = auth_client.post(
        "/auth/register",
        json={
            "full_name": "Alice Dup",
            "email": "alice@med.edu",
            "password": "StrongPassword!123",
            "role": "student",
        },
    )
    assert dup.status_code == 409

    login_bad = auth_client.post(
        "/auth/login",
        json={"email": "alice@med.edu", "password": "WrongPassword!"},
    )
    assert login_bad.status_code == 401

    login_ok = auth_client.post(
        "/auth/login",
        json={"email": "alice@med.edu", "password": "StrongPassword!123"},
    )
    assert login_ok.status_code == 200
    assert "access_token" in login_ok.json()

    me_resp = auth_client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["full_name"] == "Alice Student"


def test_missing_invalid_and_expired_tokens_return_401(auth_client):
    assert auth_client.get("/auth/me").status_code == 401
    assert (
        auth_client.get("/auth/me", headers={"Authorization": "Bearer not-a-jwt"}).status_code
        == 401
    )

    settings = get_settings()
    now = datetime.now(timezone.utc)
    expired_payload = {
        "sub": "usr_expired",
        "email": "exp@med.edu",
        "full_name": "Expired User",
        "role": "student",
        "type": "access",
        "jti": "expiredjti",
        "iat": int((now - timedelta(hours=2)).timestamp()),
        "exp": int((now - timedelta(hours=1)).timestamp()),
    }
    expired_token = jwt.encode(
        expired_payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm
    )
    resp = auth_client.get("/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert resp.status_code == 401
    assert "expired" in resp.json()["detail"].lower()


def test_refresh_rotation_and_logout_revocation(auth_client):
    _, access_token, refresh_token = make_user_and_token(
        auth_client,
        email="bob@med.edu",
        password="StrongPassword!123",
        full_name="Bob Student",
        role="student",
    )

    refreshed = auth_client.post("/auth/refresh", json={"refresh_token": refresh_token})
    assert refreshed.status_code == 200
    new_access = refreshed.json()["access_token"]
    new_refresh = refreshed.json()["refresh_token"]

    # Old refresh token must be revoked after rotation
    reuse = auth_client.post("/auth/refresh", json={"refresh_token": refresh_token})
    assert reuse.status_code == 401

    logout_resp = auth_client.post(
        "/auth/logout",
        json={"refresh_token": new_refresh},
        headers={"Authorization": f"Bearer {new_access}"},
    )
    assert logout_resp.status_code == 200

    after_logout = auth_client.post("/auth/refresh", json={"refresh_token": new_refresh})
    assert after_logout.status_code == 401


def test_rbac_admin_routes_and_student_privacy(auth_client, mock_db):
    student_a, tok_a, _ = make_user_and_token(
        auth_client, "sa@med.edu", "Password!123", "Student A", "student"
    )
    student_b, tok_b, _ = make_user_and_token(
        auth_client, "sb@med.edu", "Password!123", "Student B", "student"
    )
    _, tok_prof, _ = make_user_and_token(
        auth_client, "prof@med.edu", "Password!123", "Dr. Rao", "professor"
    )
    _, tok_admin, _ = make_user_and_token(
        auth_client, "admin@med.edu", "Password!123", "Admin User", "admin"
    )

    # Seed private viva records
    mock_db["viva_sessions"].insert_many(
        [
            {
                "session_id": "s_a",
                "user_id": student_a["user_id"],
                "modality": "audio",
                "score": 88,
                "created_at": datetime.now(timezone.utc),
            },
            {
                "session_id": "s_b",
                "user_id": student_b["user_id"],
                "modality": "image",
                "score": 72,
                "created_at": datetime.now(timezone.utc),
            },
        ]
    )

    # Student cannot access admin routes
    assert (
        auth_client.get("/admin/users", headers={"Authorization": f"Bearer {tok_a}"}).status_code
        == 403
    )
    assert (
        auth_client.get("/admin/users", headers={"Authorization": f"Bearer {tok_prof}"}).status_code
        == 403
    )
    admin_users = auth_client.get("/admin/users", headers={"Authorization": f"Bearer {tok_admin}"})
    assert admin_users.status_code == 200
    assert admin_users.json()["total"] == 4

    # Student A querying history with student_b's ID STILL only gets Student A's own record!
    hist_a = auth_client.get(
        f"/viva/history?student_id={student_b['user_id']}",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert hist_a.status_code == 200
    assert all(item["user_id"] == student_a["user_id"] for item in hist_a.json()["items"])

    # Professor can view both students' records
    hist_prof = auth_client.get("/viva/history", headers={"Authorization": f"Bearer {tok_prof}"})
    assert hist_prof.status_code == 200
    assert hist_prof.json()["total"] == 2

    # Admin updates role
    role_upd = auth_client.patch(
        f"/admin/users/{student_b['user_id']}/role",
        json={"role": "professor"},
        headers={"Authorization": f"Bearer {tok_admin}"},
    )
    assert role_upd.status_code == 200
    assert role_upd.json()["role"] == "professor"
