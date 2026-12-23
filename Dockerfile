# street-scene-analyzer demo service (CPU only).
# Build:  docker build -t street-scene-analyzer .
# Run:    docker run --rm -p 8000:8000 street-scene-analyzer
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_THREAD_LIMIT=1 \
    STREET_SCENE_MODELS_DIR=/opt/models

# Tesseract with the Turkish language pack (Apache-2.0); libglib is needed by OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-tur libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ATTRIBUTION.md ./
COPY src ./src
RUN pip install ".[api]"

# Models are fetched at build time and verified against the pinned SHA-256 checksums.
COPY scripts/download_models.py ./scripts/download_models.py
RUN python scripts/download_models.py --dir /opt/models

COPY app ./app
COPY configs ./configs
COPY samples ./samples

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
