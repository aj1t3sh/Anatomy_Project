FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi>=0.115.0 uvicorn[standard]>=0.32.0 pydantic>=2.9.0 \
    pydantic-settings>=2.6.0 python-dotenv>=1.0.1 email-validator>=2.2.0 \
    PyJWT[crypto]>=2.9.0 argon2-cffi>=23.1.0 pymongo>=4.10.0

COPY shared/ /app/shared/
COPY auth_service/ /app/auth_service/

EXPOSE 8001
CMD ["uvicorn", "auth_service.main:app", "--host", "0.0.0.0", "--port", "8001"]
