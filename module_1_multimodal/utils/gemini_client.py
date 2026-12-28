"""Reusable Google Gemini client wrapper with JSON extraction, validation, and error handling."""

import json
import re
from typing import Any, Dict, Type, TypeVar

from fastapi import HTTPException, status
from pydantic import BaseModel, ValidationError

from shared.config import get_settings
from shared.logging import setup_logging

logger = setup_logging("module_1.gemini")
T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from Gemini output, handling optional markdown fences gracefully."""
    if not raw_text or not raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini returned an empty response.",
        )
    text = raw_text.strip()
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Gemini returned malformed JSON that could not be parsed.",
            )
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Gemini returned invalid JSON: {exc}",
            )

    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini JSON output must be an object.",
        )
    return parsed


def validate_gemini_response(raw_text: str, schema: Type[T]) -> T:
    data = extract_json_object(raw_text)
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini response failed schema validation: {exc.errors()}",
        )


def _handle_gemini_exception(exc: Exception) -> None:
    msg = str(exc)
    lower = msg.lower()
    logger.error("Gemini API call failed: %s", msg)
    if "429" in msg or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Gemini API rate limit or quota exceeded. Please retry shortly.",
        )
    if "api_key" in lower or "permission" in lower or "401" in msg or "403" in msg:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini API authentication failed. Verify GEMINI_API_KEY configuration.",
        )
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"Gemini API error: {msg}",
    )


class GeminiClient:
    """Thin wrapper over google-genai SDK to enable clean mocking in automated tests."""

    def _get_client(self):
        settings = get_settings()
        if not settings.gemini_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "GEMINI_API_KEY is not configured. Set a valid Gemini API key in your .env file "
                    "to enable live multimodal analysis."
                ),
            )
        from google import genai

        return genai.Client(api_key=settings.gemini_api_key)

    def generate_text(self, prompt: str, system_instruction: str = "") -> str:
        settings = get_settings()
        client = self._get_client()
        from google.genai import types

        try:
            config = types.GenerateContentConfig(
                system_instruction=system_instruction or None,
                response_mime_type="application/json",
                temperature=0.2,
            )
            response = client.models.generate_content(
                model=settings.gemini_model_text,
                contents=prompt,
                config=config,
            )
            return response.text or ""
        except HTTPException:
            raise
        except Exception as exc:
            _handle_gemini_exception(exc)
            raise

    def generate_multimodal(self, prompt: str, file_bytes: bytes, mime_type: str) -> str:
        settings = get_settings()
        client = self._get_client()
        from google.genai import types

        try:
            part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            )
            response = client.models.generate_content(
                model=settings.gemini_model_multimodal,
                contents=[part, prompt],
                config=config,
            )
            return response.text or ""
        except HTTPException:
            raise
        except Exception as exc:
            _handle_gemini_exception(exc)
            raise


_default_client = GeminiClient()


def get_gemini_client() -> GeminiClient:
    return _default_client
