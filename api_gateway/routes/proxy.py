"""Reverse-proxy routing helpers forwarding requests to backend microservices."""

from typing import Dict
import httpx
from fastapi import HTTPException, Request, Response, status

from shared.logging import setup_logging

logger = setup_logging("api_gateway.proxy")

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


async def forward_request(
    request: Request,
    target_base_url: str,
    target_path: str,
    timeout_seconds: float = 180.0,
) -> Response:
    url = f"{target_base_url.rstrip('/')}/{target_path.lstrip('/')}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    headers: Dict[str, str] = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }
    body = await request.body()

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            upstream = await client.request(
                method=request.method,
                url=url,
                headers=headers,
                content=body,
            )
    except httpx.TimeoutException:
        logger.error("Timeout forwarding %s %s", request.method, url)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Downstream service timed out handling {target_path}.",
        )
    except httpx.RequestError as exc:
        logger.error("Upstream connection error for %s: %s", url, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Downstream service is currently unavailable: {target_base_url}",
        )

    response_headers = {
        k: v
        for k, v in upstream.headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS
    }
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=response_headers,
        media_type=upstream.headers.get("content-type"),
    )
