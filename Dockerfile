# syntax=docker/dockerfile:1
# Trustworthy ML Toolkit API image (CPU-only, non-root).
#   docker build -t trustworthy-ml-api .
# Secrets (ML_*_KEY) are NEVER baked in; pass them at runtime (see .env.example).

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1
# CPU-only PyTorch from the official index (pin with --build-arg TORCH_SPEC=torch==X.Y.Z).
ARG TORCH_SPEC=torch
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /src
RUN pip install --index-url "${TORCH_INDEX_URL}" "${TORCH_SPEC}"
COPY requirements/constraints.txt requirements/constraints.txt
COPY pyproject.toml README.md LICENSE ./
COPY core_engine core_engine
COPY fastapi_boilerplate fastapi_boilerplate
# Non-editable install, versions pinned by the shared constraints file.
RUN pip install -c requirements/constraints.txt ".[api,storage,trees]"

FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ML_TRACE_DB=/data/traces/predictions.db
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home \
       --shell /usr/sbin/nologin app \
    && mkdir -p /data/traces /artifacts \
    && chown -R app:app /data
COPY --from=builder /opt/venv /opt/venv
WORKDIR /home/app
USER app:app
VOLUME ["/data/traces"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=4).status == 200 else 1)"]
# Single worker on purpose: the rate limiter is in-process memory (see README).
CMD ["uvicorn", "--factory", "fastapi_boilerplate.app.main:create_app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
