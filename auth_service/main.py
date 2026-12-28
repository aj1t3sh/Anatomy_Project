"""FastAPI entry point for the Authentication & RBAC Microservice."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Query, status
from fastapi.middleware.cors import CORSMiddleware

from auth_service.schemas.auth_schemas import (
    DashboardStatsResponse,
    LoginRequest,
    LogoutRequest,
    MessageResponse,
    ProfileUpdateRequest,
    RefreshRequest,
    RegisterRequest,
    RoleUpdateRequest,
    TokenResponse,
    UserResponse,
    VivaHistoryResponse,
)
from auth_service.services.auth_service import (
    authenticate_user,
    delete_user_account,
    get_dashboard_stats,
    get_user_profile,
    get_viva_history,
    list_users,
    logout_user,
    refresh_user_tokens,
    register_user,
    seed_default_admin,
    update_user_profile,
    update_user_role,
)
from shared.config import get_settings
from shared.database import check_database_health, ensure_indexes, get_database
from shared.dependencies import get_current_user, register_exception_handlers, require_roles
from shared.logging import setup_logging
from shared.schemas import HealthResponse, PaginatedResponse, TokenUser, UserRole

SERVICE_NAME = "auth_service"
logger = setup_logging(SERVICE_NAME)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        db = get_database()
        ensure_indexes(db)
        seed_default_admin(db)
        logger.info("%s initialized successfully.", SERVICE_NAME)
    except Exception as exc:
        logger.warning("Startup DB initialization skipped/deferred: %s", exc)
    yield


app = FastAPI(
    title="Anatomy – AI Viva Examiner | Auth & User Service",
    description="JWT authentication, refresh tokens, Argon2id password hashing, RBAC, and dashboard analytics.",
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_exception_handlers(app, SERVICE_NAME)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    db_ok = check_database_health()
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        service=SERVICE_NAME,
        details={"mongodb_connected": db_ok},
    )


@app.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED, tags=["Auth"])
def register(payload: RegisterRequest):
    return register_user(get_database(), payload)


@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
def login(payload: LoginRequest):
    return authenticate_user(get_database(), payload)


@app.post("/auth/refresh", response_model=TokenResponse, tags=["Auth"])
def refresh(payload: RefreshRequest):
    return refresh_user_tokens(get_database(), payload.refresh_token)


@app.post("/auth/logout", response_model=MessageResponse, tags=["Auth"])
def logout(
    payload: LogoutRequest = LogoutRequest(),
    current_user: TokenUser = Depends(get_current_user),
):
    logout_user(get_database(), current_user, payload.refresh_token)
    return MessageResponse(message="Logged out successfully.")


@app.get("/auth/me", response_model=UserResponse, tags=["Auth"])
def me(current_user: TokenUser = Depends(get_current_user)):
    return get_user_profile(get_database(), current_user.user_id)


@app.put("/auth/me", response_model=UserResponse, tags=["Auth"])
def update_me(
    payload: ProfileUpdateRequest,
    current_user: TokenUser = Depends(get_current_user),
):
    return update_user_profile(get_database(), current_user.user_id, payload)


@app.get("/admin/users", response_model=PaginatedResponse, tags=["Admin"])
def admin_list_users(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _: TokenUser = Depends(require_roles([UserRole.ADMIN])),
):
    return list_users(get_database(), limit=limit, offset=offset)


@app.patch("/admin/users/{user_id}/role", response_model=UserResponse, tags=["Admin"])
def admin_update_role(
    user_id: str,
    payload: RoleUpdateRequest,
    _: TokenUser = Depends(require_roles([UserRole.ADMIN])),
):
    return update_user_role(get_database(), user_id, payload.role)


@app.delete("/admin/users/{user_id}", response_model=MessageResponse, tags=["Admin"])
def admin_delete_user(
    user_id: str,
    current_user: TokenUser = Depends(require_roles([UserRole.ADMIN])),
):
    delete_user_account(get_database(), user_id, current_user)
    return MessageResponse(message="User deleted successfully.")


@app.get("/dashboard/stats", response_model=DashboardStatsResponse, tags=["Dashboard"])
def dashboard_stats(current_user: TokenUser = Depends(get_current_user)):
    return get_dashboard_stats(get_database(), current_user)


@app.get("/viva/history", response_model=VivaHistoryResponse, tags=["History"])
def viva_history(
    student_id: Optional[str] = Query(default=None),
    modality: Optional[str] = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: TokenUser = Depends(get_current_user),
):
    return get_viva_history(
        get_database(),
        current_user=current_user,
        student_id=student_id,
        modality=modality,
        limit=limit,
        offset=offset,
    )
