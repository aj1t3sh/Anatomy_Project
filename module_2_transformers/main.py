"""FastAPI entry point for Module 2: Custom From-Scratch PyTorch Transformers."""

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from module_2_transformers.inference import TransformerRegistry, get_transformer_registry
from module_2_transformers.schemas import (
    DecoderGenerateRequest,
    DecoderGenerateResponse,
    EncoderPredictRequest,
    EncoderPredictResponse,
    ModelsMetadataResponse,
    Seq2SeqSummarizeRequest,
    Seq2SeqSummarizeResponse,
)
from shared.config import get_settings
from shared.dependencies import get_current_user, register_exception_handlers
from shared.schemas import HealthResponse, TokenUser

SERVICE_NAME = "module_2_transformers"

app = FastAPI(
    title="Anatomy – AI Viva Examiner | Module 2 (Custom Transformers)",
    description=(
        "Three from-scratch PyTorch Transformer architectures: Encoder-Only Classifier, "
        "Decoder-Only Causal Generator, and Encoder-Decoder Revision Note Summarizer."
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


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health(registry: TransformerRegistry = Depends(get_transformer_registry)):
    models = registry.list_models()
    trained_count = sum(1 for m in models if m["trained"])
    return HealthResponse(
        status="healthy" if trained_count == 3 else "degraded",
        service=SERVICE_NAME,
        details={
            "trained_models": trained_count,
            "total_models": len(models),
            "models": {m["id"]: m["trained"] for m in models},
        },
    )


@app.post("/module2/encoder/predict", response_model=EncoderPredictResponse, tags=["Encoder-Only"])
def encoder_predict(
    payload: EncoderPredictRequest,
    _: TokenUser = Depends(get_current_user),
    registry: TransformerRegistry = Depends(get_transformer_registry),
):
    return registry.predict_encoder(payload.question)


@app.post("/module2/decoder/generate", response_model=DecoderGenerateResponse, tags=["Decoder-Only"])
def decoder_generate(
    payload: DecoderGenerateRequest,
    _: TokenUser = Depends(get_current_user),
    registry: TransformerRegistry = Depends(get_transformer_registry),
):
    return registry.generate_decoder(
        prompt=payload.prompt,
        temperature=payload.temperature,
        top_k=payload.top_k,
        top_p=payload.top_p,
        max_new_tokens=payload.max_new_tokens,
        seed=payload.seed,
    )


@app.post(
    "/module2/encoder-decoder/summarize",
    response_model=Seq2SeqSummarizeResponse,
    tags=["Encoder-Decoder"],
)
def seq2seq_summarize(
    payload: Seq2SeqSummarizeRequest,
    _: TokenUser = Depends(get_current_user),
    registry: TransformerRegistry = Depends(get_transformer_registry),
):
    return registry.summarize_seq2seq(
        passage=payload.passage,
        max_new_tokens=payload.max_new_tokens,
        temperature=payload.temperature,
    )


@app.get("/module2/models", response_model=ModelsMetadataResponse, tags=["Reporting"])
def list_models(
    _: TokenUser = Depends(get_current_user),
    registry: TransformerRegistry = Depends(get_transformer_registry),
):
    return {"models": registry.list_models()}


@app.get("/module2/training/history", tags=["Reporting"])
def training_history(
    _: TokenUser = Depends(get_current_user),
    registry: TransformerRegistry = Depends(get_transformer_registry),
):
    return registry.get_training_history()


@app.get("/module2/evaluation", tags=["Reporting"])
def evaluation_report(
    _: TokenUser = Depends(get_current_user),
    registry: TransformerRegistry = Depends(get_transformer_registry),
):
    return registry.get_evaluation_report()
