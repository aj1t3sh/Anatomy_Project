"""Independent Module 1 Service B: Spoken Audio Viva Evaluation via Google Gemini."""

from pathlib import Path
import uuid
from fastapi import UploadFile
from pymongo.database import Database

from module_1_multimodal.prompts.prompts import AUDIO_EVALUATION_PROMPT
from module_1_multimodal.schemas.schemas import AudioVivaResponse
from module_1_multimodal.utils.file_validation import (
    AUDIO_EXTENSIONS,
    AUDIO_MIME_PREFIXES,
    read_and_validate_upload,
)
from module_1_multimodal.utils.gemini_client import GeminiClient, validate_gemini_response
from shared.config import get_settings
from shared.schemas import TokenUser, utc_now


def _infer_audio_mime(filename: str, content_type: str) -> str:
    if content_type.startswith("audio/"):
        return content_type
    ext = Path(filename).suffix.lower()
    mapping = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".aac": "audio/aac",
        ".webm": "audio/webm",
    }
    return mapping.get(ext, "audio/wav")


async def evaluate_audio_viva(
    file: UploadFile,
    question: str,
    expected_answer: str,
    user: TokenUser,
    db: Database,
    gemini_client: GeminiClient,
) -> AudioVivaResponse:
    settings = get_settings()
    data, content_type, safe_name = await read_and_validate_upload(
        upload=file,
        allowed_extensions=AUDIO_EXTENSIONS,
        allowed_mime_prefixes=AUDIO_MIME_PREFIXES,
        max_size_mb=settings.max_audio_size_mb,
        label="audio",
    )
    mime_type = _infer_audio_mime(safe_name, content_type)
    prompt = (
        AUDIO_EVALUATION_PROMPT.replace("{question}", question.strip()).replace(
            "{expected_answer}",
            (expected_answer or "Standard textbook human anatomy").strip(),
        )
    )

    raw_response = gemini_client.generate_multimodal(
        prompt=prompt, file_bytes=data, mime_type=mime_type
    )
    result = validate_gemini_response(raw_response, AudioVivaResponse)

    now = utc_now()
    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    db["viva_answers"].insert_one(
        {
            "answer_id": f"ans_{uuid.uuid4().hex[:12]}",
            "session_id": session_id,
            "user_id": user.user_id,
            "user_name": user.full_name,
            "filename": safe_name,
            "question": question.strip(),
            "transcript": result.transcript,
            "accuracy_score": result.accuracy_score,
            "missing_points": result.missing_points,
            "terminology_errors": result.terminology_errors,
            "created_at": now,
        }
    )
    db["viva_sessions"].insert_one(
        {
            "session_id": session_id,
            "user_id": user.user_id,
            "user_name": user.full_name,
            "modality": "audio",
            "prompt": question.strip(),
            "score": result.accuracy_score,
            "missing_points": result.missing_points,
            "terminology_errors": result.terminology_errors,
            "response": result.model_dump(),
            "created_at": now,
        }
    )
    return result
