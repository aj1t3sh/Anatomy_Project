"""Shared FastAPI dependencies for JWT validation, RBAC, and error handling."""

from typing import Callable, Iterable
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from shared.authentication import decode_token
from shared.schemas import ErrorResponse, TokenUser, UserRole

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> TokenUser:
    """Validate Bearer JWT access token and return the authenticated user context."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_token(credentials.credentials, expected_type="access")
    try:
        role = UserRole(payload["role"])
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token contains an invalid role claim.",
        )

    return TokenUser(
        user_id=str(payload["sub"]),
        email=str(payload.get("email", "")),
        full_name=str(payload.get("full_name", "")),
        role=role,
        jti=str(payload.get("jti", "")),
    )


def require_roles(allowed_roles: Iterable[UserRole]) -> Callable:
    """Factory dependency enforcing role-based access control (returns 403 when forbidden)."""
    allowed = set(allowed_roles)

    def _checker(current_user: TokenUser = Depends(get_current_user)) -> TokenUser:
        if current_user.role not in allowed:
            allowed_names = ", ".join(sorted(r.value for r in allowed))
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied for role '{current_user.role.value}'. Required: {allowed_names}.",
            )
        return current_user

    return _checker


def enforce_owner_or_staff(current_user: TokenUser, owner_user_id: str) -> None:
    """Ensure students can only view their own records; professors/admins may review."""
    if current_user.role in {UserRole.PROFESSOR, UserRole.ADMIN}:
        return
    if current_user.user_id != owner_user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access another student's private record.",
        )


def register_exception_handlers(app: FastAPI, service_name: str) -> None:
    """Install consistent JSON error responses across every FastAPI microservice."""

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        payload = ErrorResponse(
            error=f"HTTP_{exc.status_code}",
            detail=str(exc.detail),
            status_code=exc.status_code,
            service=service_name,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(mode="json"),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        payload = ErrorResponse(
            error="INTERNAL_SERVER_ERROR",
            detail=str(exc),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            service=service_name,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(mode="json"),
        )
