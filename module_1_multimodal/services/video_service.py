"""Independent Module 1 Service C: Anatomy Lecture / Dissection Video Analysis via Google Gemini."""

from pathlib import Path
import uuid
from fastapi import UploadFile
from pymongo.database import Database

from module_1_multimodal.prompts.prompts import VIDEO_ANALYSIS_PROMPT
from module_1_multimodal.schemas.schemas import VideoAnalysisResponse
from module_1_multimodal.utils.file_validation import (
    VIDEO_EXTENSIONS,
    VIDEO_MIME_PREFIXES,
    read_and_validate_upload,
)
from module_1_multimodal.utils.gemini_client import GeminiClient, validate_gemini_response
from shared.config import get_settings
from shared.schemas import TokenUser, utc_now


def _infer_video_mime(filename: str, content_type: str) -> str:
    if content_type.startswith("video/"):
        return content_type
    ext = Path(filename).suffix.lower()
    mapping = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
    }
    return mapping.get(ext, "video/mp4")


async def analyze_lecture_video(
    file: UploadFile,
    topic: str,
    user: TokenUser,
    db: Database,
    gemini_client: GeminiClient,
) -> VideoAnalysisResponse:
    settings = get_settings()
    data, content_type, safe_name = await read_and_validate_upload(
        upload=file,
        allowed_extensions=VIDEO_EXTENSIONS,
        allowed_mime_prefixes=VIDEO_MIME_PREFIXES,
        max_size_mb=settings.max_video_size_mb,
        label="video",
    )
    mime_type = _infer_video_mime(safe_name, content_type)
    prompt = VIDEO_ANALYSIS_PROMPT.replace(
        "{topic}", (topic or "Human anatomy lecture").strip()
    )

    raw_response = gemini_client.generate_multimodal(
        prompt=prompt, file_bytes=data, mime_type=mime_type
    )
    result = validate_gemini_response(raw_response, VideoAnalysisResponse)

    now = utc_now()
    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    db["video_analyses"].insert_one(
        {
            "analysis_id": f"vid_{uuid.uuid4().hex[:12]}",
            "session_id": session_id,
            "user_id": user.user_id,
            "user_name": user.full_name,
            "filename": safe_name,
            "topic": topic.strip() if topic else "Anatomy Lecture",
            "summary": result.summary,
            "mcqs": [m.model_dump() for m in result.mcqs],
            "created_at": now,
        }
    )
    db["viva_sessions"].insert_one(
        {
            "session_id": session_id,
            "user_id": user.user_id,
            "user_name": user.full_name,
            "modality": "video",
            "prompt": topic.strip() if topic else safe_name,
            "score": None,
            "response": result.model_dump(),
            "created_at": now,
        }
    )
    return result
