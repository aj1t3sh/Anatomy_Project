"""FastAPI entry point for Module 1: Multimodal Anatomy Examiner (Google Gemini)."""

from fastapi import Depends, FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from module_1_multimodal.schemas.schemas import (
    AudioVivaResponse,
    ImageDiagramResponse,
    TextAnatomyResponse,
    TextQuestionRequest,
    VideoAnalysisResponse,
)
from module_1_multimodal.services.audio_service import evaluate_audio_viva
from module_1_multimodal.services.image_service import evaluate_diagram_image
from module_1_multimodal.services.text_service import analyze_anatomy_text
from module_1_multimodal.services.video_service import analyze_lecture_video
from module_1_multimodal.utils.gemini_client import GeminiClient, get_gemini_client
from shared.config import get_settings
from shared.database import check_database_health, get_database
from shared.dependencies import get_current_user, register_exception_handlers
from shared.schemas import HealthResponse, TokenUser

SERVICE_NAME = "module_1_multimodal"

app = FastAPI(
    title="Anatomy – AI Viva Examiner | Module 1 (Multimodal Gemini)",
    description="Text Q&A, spoken audio viva grading, lecture video analysis, and labelled diagram evaluation.",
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


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    s = get_settings()
    return HealthResponse(
        status="healthy",
        service=SERVICE_NAME,
        details={
            "mongodb_connected": check_database_health(),
            "gemini_configured": s.gemini_configured,
            "model_text": s.gemini_model_text,
            "model_multimodal": s.gemini_model_multimodal,
        },
    )


@app.post("/module1/text", response_model=TextAnatomyResponse, tags=["Module 1 - Text"])
def text_endpoint(
    payload: TextQuestionRequest,
    current_user: TokenUser = Depends(get_current_user),
    gemini: GeminiClient = Depends(get_gemini_client),
):
    return analyze_anatomy_text(payload, current_user, get_database(), gemini)


@app.post("/module1/audio", response_model=AudioVivaResponse, tags=["Module 1 - Audio"])
async def audio_endpoint(
    file: UploadFile = File(...),
    question: str = Form(..., min_length=5),
    expected_answer: str = Form(default=""),
    current_user: TokenUser = Depends(get_current_user),
    gemini: GeminiClient = Depends(get_gemini_client),
):
    return await evaluate_audio_viva(
        file=file,
        question=question,
        expected_answer=expected_answer,
        user=current_user,
        db=get_database(),
        gemini_client=gemini,
    )


@app.post("/module1/video", response_model=VideoAnalysisResponse, tags=["Module 1 - Video"])
async def video_endpoint(
    file: UploadFile = File(...),
    topic: str = Form(default="Human anatomy lecture"),
    current_user: TokenUser = Depends(get_current_user),
    gemini: GeminiClient = Depends(get_gemini_client),
):
    return await analyze_lecture_video(
        file=file,
        topic=topic,
        user=current_user,
        db=get_database(),
        gemini_client=gemini,
    )


@app.post("/module1/image", response_model=ImageDiagramResponse, tags=["Module 1 - Image"])
async def image_endpoint(
    file: UploadFile = File(...),
    topic: str = Form(default="Human anatomy diagram"),
    expected_labels: str = Form(default=""),
    current_user: TokenUser = Depends(get_current_user),
    gemini: GeminiClient = Depends(get_gemini_client),
):
    return await evaluate_diagram_image(
        file=file,
        topic=topic,
        expected_labels=expected_labels,
        user=current_user,
        db=get_database(),
        gemini_client=gemini,
    )
