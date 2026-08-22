# Runtime image shared by the local FastAPI service and Streamlit review client.
# The digest is pinned deliberately; update it only as part of a reviewed release.
FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# The container runs application processes without root privileges. The mounted
# Phase 10 artifact remains read-only through the Compose configuration.
RUN groupadd --gid 10001 fraudapp \
    && useradd --uid 10001 --gid fraudapp --create-home --shell /bin/false fraudapp \
    && mkdir --parents /app/models/final \
    && chmod 755 /app/models /app/models/final

# Only runtime code and the immutable Phase 10 provenance records are copied.
# The model artifact is deliberately not part of the build context or image.
COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api
COPY app ./app
COPY reports/phase-10-model-selection.json ./reports/phase-10-model-selection.json
COPY reports/phase-10-final-test-evaluation.json ./reports/phase-10-final-test-evaluation.json

RUN python -m pip install --upgrade pip \
    && python -m pip install ".[api,app]"

USER fraudapp

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
