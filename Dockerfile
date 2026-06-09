# syntax=docker/dockerfile:1.6
#
# AeroVision — production image
# ──────────────────────────────
# Two-stage build keeps the final image small:
#   1) builder  — installs Python deps into a venv
#   2) runtime  — minimal slim image, copies the venv + app
#
# Build:  docker build -t aerovision:latest .
# Run:    docker run --rm -p 8501:8501 --env-file .env \
#             -v aerovision_data:/app/logs aerovision:latest
#
# The `-v aerovision_data:/app/logs` mount keeps the SQLite history DB
# (logs/aerovision.db) AND the rotating logs alive between container restarts.

# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenCV needs a couple of native libs even with opencv-python-headless
# (ffmpeg / video codec runtime symbols).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgl1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip \
 && /opt/venv/bin/pip install -r requirements.txt \
 && /opt/venv/bin/pip install tenacity

# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    LOG_FILE=/app/logs/aerovision.log \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHERSTATS=false

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgl1 \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app . /app
RUN mkdir -p /app/logs && chown -R app:app /app

# /app/logs holds aerovision.log AND aerovision.db — keep it on a volume
# so analyses survive container restarts.
VOLUME ["/app/logs"]

USER app
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl --fail --silent http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py"]
