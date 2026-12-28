FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi>=0.115.0 uvicorn[standard]>=0.32.0 pydantic>=2.9.0 \
    pydantic-settings>=2.6.0 python-dotenv>=1.0.1 python-multipart>=0.0.12 \
    PyJWT[crypto]>=2.9.0 argon2-cffi>=23.1.0 pymongo>=4.10.0 \
    google-genai>=1.0.0 chromadb>=0.5.15 sentence-transformers>=3.0.0 \
    pypdf>=5.0.0 beautifulsoup4>=4.12.0 lxml>=5.3.0 numpy>=1.26.0

COPY shared/ /app/shared/
COPY datasets/ /app/datasets/
COPY module_3_rag/ /app/module_3_rag/

EXPOSE 8004
CMD ["uvicorn", "module_3_rag.main:app", "--host", "0.0.0.0", "--port", "8004"]
