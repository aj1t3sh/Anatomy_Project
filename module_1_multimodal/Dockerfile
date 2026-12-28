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
    google-genai>=1.0.0 Pillow>=10.4.0

COPY shared/ /app/shared/
COPY module_1_multimodal/ /app/module_1_multimodal/

EXPOSE 8002
CMD ["uvicorn", "module_1_multimodal.main:app", "--host", "0.0.0.0", "--port", "8002"]
