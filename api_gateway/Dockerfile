FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi>=0.115.0 uvicorn[standard]>=0.32.0 pydantic>=2.9.0 \
    pydantic-settings>=2.6.0 python-dotenv>=1.0.1 httpx>=0.27.0 \
    PyJWT[crypto]>=2.9.0 argon2-cffi>=23.1.0 pymongo>=4.10.0

COPY shared/ /app/shared/
COPY api_gateway/ /app/api_gateway/

EXPOSE 8000
CMD ["uvicorn", "api_gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
