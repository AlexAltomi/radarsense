# Build from the repository root: the replay server needs dsp/ and training/splits.json.
FROM python:3.12-slim
WORKDIR /app
COPY backend/replay/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 app
COPY dsp/radarsense_dsp dsp/radarsense_dsp
COPY backend/replay/replay backend/replay/replay
COPY training/splits.json training/splits.json
ENV PYTHONPATH=/app/dsp:/app/backend/replay \
    PYTHONUNBUFFERED=1 \
    RADARSENSE_CACHE_DIR=/data/processed \
    RADARSENSE_SPLITS=/app/training/splits.json
USER app
EXPOSE 8001
CMD ["uvicorn", "replay.main:app", "--host", "0.0.0.0", "--port", "8001"]
