"""Independent Module 1 Service D: Labelled Anatomy Diagram Evaluation via Google Gemini."""

from pathlib import Path
import uuid
from fastapi import UploadFile
from pymongo.database import Database

from module_1_multimodal.prompts.prompts import IMAGE_DIAGRAM_PROMPT
from module_1_multimodal.schemas.schemas import ImageDiagramResponse
from module_1_multimodal.utils.file_validation import (
    IMAGE_EXTENSIONS,
    IMAGE_MIME_PREFIXES,
    read_and_validate_upload,
)
from module_1_multimodal.utils.gemini_client import GeminiClient, validate_gemini_response
from shared.config import get_settings
from shared.schemas import TokenUser, utc_now


def _infer_image_mime(filename: str, content_type: str) -> str:
    if content_type.startswith("image/"):
        return content_type
    ext = Path(filename).suffix.lower()
    mapping = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    return mapping.get(ext, "image/png")


async def evaluate_diagram_image(
    file: UploadFile,
    topic: str,
    expected_labels: str,
    user: TokenUser,
    db: Database,
    gemini_client: GeminiClient,
) -> ImageDiagramResponse:
    settings = get_settings()
    data, content_type, safe_name = await read_and_validate_upload(
        upload=file,
        allowed_extensions=IMAGE_EXTENSIONS,
        allowed_mime_prefixes=IMAGE_MIME_PREFIXES,
        max_size_mb=settings.max_image_size_mb,
        label="image",
    )
    mime_type = _infer_image_mime(safe_name, content_type)
    prompt = (
        IMAGE_DIAGRAM_PROMPT.replace(
            "{topic}", (topic or "Human anatomy diagram").strip()
        ).replace(
            "{expected_labels}",
            (expected_labels or "Verify all visible anatomical labels against textbook anatomy.").strip(),
        )
    )

    raw_response = gemini_client.generate_multimodal(
        prompt=prompt, file_bytes=data, mime_type=mime_type
    )
    result = validate_gemini_response(raw_response, ImageDiagramResponse)

    now = utc_now()
    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    incorrect_labels = [lbl.expected for lbl in result.labels if not lbl.correct]
    db["diagram_submissions"].insert_one(
        {
            "submission_id": f"diag_{uuid.uuid4().hex[:12]}",
            "session_id": session_id,
            "user_id": user.user_id,
            "user_name": user.full_name,
            "filename": safe_name,
            "topic": topic.strip() if topic else "Anatomy Diagram",
            "labels": [l.model_dump() for l in result.labels],
            "overall_score": result.overall_score,
            "missing_labels": result.missing_labels,
            "unreadable_labels": result.unreadable_labels,
            "created_at": now,
        }
    )
    db["viva_sessions"].insert_one(
        {
            "session_id": session_id,
            "user_id": user.user_id,
            "user_name": user.full_name,
            "modality": "image",
            "prompt": topic.strip() if topic else safe_name,
            "score": result.overall_score,
            "incorrect_labels": incorrect_labels,
            "missing_points": result.missing_labels,
            "response": result.model_dump(),
            "created_at": now,
        }
    )
    return result
