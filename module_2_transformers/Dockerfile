FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi>=0.115.0 uvicorn[standard]>=0.32.0 pydantic>=2.9.0 \
    pydantic-settings>=2.6.0 python-dotenv>=1.0.1 \
    PyJWT[crypto]>=2.9.0 argon2-cffi>=23.1.0 pymongo>=4.10.0 \
    torch>=2.4.0 numpy>=1.26.0 scikit-learn>=1.5.0

COPY shared/ /app/shared/
COPY datasets/ /app/datasets/
COPY module_2_transformers/ /app/module_2_transformers/

EXPOSE 8003
CMD ["uvicorn", "module_2_transformers.main:app", "--host", "0.0.0.0", "--port", "8003"]
