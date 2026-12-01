# Build from the repository root, like the replay image.
FROM python:3.12-slim
WORKDIR /app
COPY backend/api/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 app
COPY backend/api/app backend/api/app
ENV PYTHONPATH=/app/backend/api \
    PYTHONUNBUFFERED=1 \
    RADARSENSE_MODELS_DIR=/data/models/registry \
    RADARSENSE_DB_PATH=/data/db/api.db
USER app
EXPOSE 8002
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
