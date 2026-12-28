"""Independent Module 1 Service A: Text Anatomy Q&A via Google Gemini."""

import uuid
from pymongo.database import Database

from module_1_multimodal.prompts.prompts import TEXT_SYSTEM_PROMPT
from module_1_multimodal.schemas.schemas import TextAnatomyResponse, TextQuestionRequest
from module_1_multimodal.utils.gemini_client import GeminiClient, validate_gemini_response
from shared.schemas import TokenUser, utc_now


def analyze_anatomy_text(
    req: TextQuestionRequest,
    user: TokenUser,
    db: Database,
    gemini_client: GeminiClient,
) -> TextAnatomyResponse:
    context = f"\nOrgan system focus: {req.organ_system}" if req.organ_system else ""
    prompt = f"Anatomy viva question: {req.question.strip()}{context}"

    raw_response = gemini_client.generate_text(prompt=prompt, system_instruction=TEXT_SYSTEM_PROMPT)
    result = validate_gemini_response(raw_response, TextAnatomyResponse)

    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    db["viva_sessions"].insert_one(
        {
            "session_id": session_id,
            "user_id": user.user_id,
            "user_name": user.full_name,
            "modality": "text",
            "prompt": req.question.strip(),
            "organ_system": req.organ_system,
            "response": result.model_dump(),
            "score": None,
            "created_at": utc_now(),
        }
    )
    return result
