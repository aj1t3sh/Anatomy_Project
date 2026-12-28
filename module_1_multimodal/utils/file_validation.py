"""Upload validation, MIME checks, size enforcement, and filename sanitization."""

from pathlib import Path
import re
import uuid

from fastapi import HTTPException, UploadFile, status

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".aac"}
AUDIO_MIME_PREFIXES = ("audio/", "video/webm")

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
VIDEO_MIME_PREFIXES = ("video/",)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
IMAGE_MIME_PREFIXES = ("image/",)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    base = Path(filename or "upload").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return f"{uuid.uuid4().hex[:10]}_{cleaned or 'file'}"


async def read_and_validate_upload(
    upload: UploadFile,
    allowed_extensions: set[str],
    allowed_mime_prefixes: tuple[str, ...],
    max_size_mb: int,
    label: str,
) -> tuple[bytes, str, str]:
    filename = upload.filename or ""
    ext = Path(filename).suffix.lower()
    content_type = (upload.content_type or "application/octet-stream").lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {label} file extension '{ext}'. Allowed: {sorted(allowed_extensions)}",
        )

    if content_type != "application/octet-stream" and not content_type.startswith(allowed_mime_prefixes):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {label} MIME type '{content_type}'.",
        )

    max_bytes = max_size_mb * 1024 * 1024
    data = await upload.read()
    if len(data) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {label} file is empty.",
        )
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"{label.capitalize()} file exceeds the maximum allowed size of {max_size_mb} MB.",
        )

    safe_name = sanitize_filename(filename)
    return data, content_type, safe_name
