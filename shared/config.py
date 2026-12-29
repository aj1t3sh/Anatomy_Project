"""Centralized environment-driven configuration shared by all microservices."""

from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Environment
    environment: str = "development"
    log_level: str = "INFO"

    # JWT / Security
    jwt_secret_key: str = "dev-insecure-change-me-before-production-use-64chars"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://localhost:80"

    # MongoDB
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "anatomy_viva_db"

    # Google Gemini API
    gemini_api_key: str = ""
    gemini_model_text: str = "gemini-3.5-flash-lite"
    gemini_model_multimodal: str = "gemini-3.5-flash-lite"

    # File upload constraints
    max_audio_size_mb: int = 25
    max_video_size_mb: int = 100
    max_image_size_mb: int = 10
    max_document_size_mb: int = 25
    upload_dir: str = "./uploads"

    # Module 2: Custom Transformers
    module2_checkpoint_dir: str = "./module_2_transformers/checkpoints"
    module2_dataset_dir: str = "./datasets/processed"
    module2_default_device: str = "auto"

    # Module 3: RAG & ChromaDB
    chroma_host: str = ""
    chroma_port: int = 8000
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection_name: str = "anatomy_knowledge_base"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    rag_chunk_size: int = 600
    rag_chunk_overlap: int = 100
    rag_default_top_k: int = 5
    rag_similarity_threshold: float = 0.35

    # Internal microservice URLs
    auth_service_url: str = "http://localhost:8001"
    module1_service_url: str = "http://localhost:8002"
    module2_service_url: str = "http://localhost:8003"
    module3_service_url: str = "http://localhost:8004"

    # Optional seed admin account
    seed_admin_email: str = "admin@anatomyviva.edu"
    seed_admin_password: str = "ChangeMeAdmin!2026"
    seed_admin_name: str = "System Administrator"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def gemini_configured(self) -> bool:
        key = (self.gemini_api_key or "").strip()
        return bool(key) and key != "your-gemini-api-key-here"


@lru_cache
def get_settings() -> Settings:
    return Settings()
