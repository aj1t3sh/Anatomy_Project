"""FastAPI API Gateway aggregating all microservices behind a single public endpoint."""

from typing import Any, Dict
import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from api_gateway.routes.proxy import forward_request
from shared.config import get_settings
from shared.dependencies import register_exception_handlers
from shared.logging import setup_logging
from shared.schemas import HealthResponse

SERVICE_NAME = "api_gateway"
logger = setup_logging(SERVICE_NAME)

app = FastAPI(
    title="Anatomy – AI Viva Examiner | API Gateway",
    description=(
        "Unified API Gateway routing requests to Authentication, Module 1 (Multimodal Gemini), "
        "Module 2 (Custom PyTorch Transformers), and Module 3 (Anatomy RAG) microservices."
    ),
    version="1.0.0",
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


def _service_map() -> Dict[str, str]:
    s = get_settings()
    return {
        "auth_service": s.auth_service_url,
        "module_1_multimodal": s.module1_service_url,
        "module_2_transformers": s.module2_service_url,
        "module_3_rag": s.module3_service_url,
    }


@app.get("/", tags=["Gateway"])
def root():
    return {
        "service": SERVICE_NAME,
        "name": "Anatomy – AI Viva Examiner",
        "version": "1.0.0",
        "docs": "/docs",
        "routes": {
            "auth": "/auth/*",
            "admin": "/admin/*",
            "dashboard": "/dashboard/*",
            "viva_history": "/viva/history",
            "module_1": "/module1/*",
            "module_2": "/module2/*",
            "module_3": "/module3/*",
            "health": "/health",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def aggregated_health():
    results: Dict[str, Any] = {}
    all_ok = True
    async with httpx.AsyncClient(timeout=5.0) as client:
        for name, base_url in _service_map().items():
            try:
                resp = await client.get(f"{base_url.rstrip('/')}/health")
                data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                ok = resp.status_code == 200 and data.get("status") in {"healthy", "ok"}
                results[name] = {
                    "reachable": True,
                    "status_code": resp.status_code,
                    "status": data.get("status", "unknown"),
                    "details": data.get("details", {}),
                }
                if not ok:
                    all_ok = False
            except Exception as exc:
                results[name] = {"reachable": False, "status": "unreachable", "error": str(exc)}
                all_ok = False

    return HealthResponse(
        status="healthy" if all_ok else "degraded",
        service=SERVICE_NAME,
        details={"services": results},
    )


@app.api_route("/auth/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], tags=["Auth"])
async def proxy_auth(path: str, request: Request):
    return await forward_request(request, get_settings().auth_service_url, f"/auth/{path}")


@app.api_route("/admin/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], tags=["Admin"])
async def proxy_admin(path: str, request: Request):
    return await forward_request(request, get_settings().auth_service_url, f"/admin/{path}")


@app.api_route("/dashboard/{path:path}", methods=["GET", "POST"], tags=["Dashboard"])
async def proxy_dashboard(path: str, request: Request):
    return await forward_request(request, get_settings().auth_service_url, f"/dashboard/{path}")


@app.api_route("/viva/{path:path}", methods=["GET", "POST"], tags=["Viva"])
async def proxy_viva(path: str, request: Request):
    return await forward_request(request, get_settings().auth_service_url, f"/viva/{path}")


@app.api_route("/module1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"], tags=["Module 1"])
async def proxy_module1(path: str, request: Request):
    return await forward_request(
        request, get_settings().module1_service_url, f"/module1/{path}", timeout_seconds=300.0
    )


@app.api_route("/module2/{path:path}", methods=["GET", "POST", "PUT", "DELETE"], tags=["Module 2"])
async def proxy_module2(path: str, request: Request):
    return await forward_request(
        request, get_settings().module2_service_url, f"/module2/{path}", timeout_seconds=180.0
    )


@app.api_route("/module3/{path:path}", methods=["GET", "POST", "PUT", "DELETE"], tags=["Module 3"])
async def proxy_module3(path: str, request: Request):
    return await forward_request(
        request, get_settings().module3_service_url, f"/module3/{path}", timeout_seconds=240.0
    )
