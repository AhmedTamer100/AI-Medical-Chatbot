# syntax=docker/dockerfile:1
FROM python:3.12-slim

# System runtime library required by CPU PyTorch / ChromaDB (hnswlib / OpenMP) on Debian slim.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Pin uv to the exact version that generated uv.lock for reproducible installs.
COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/models \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install all Python dependencies at their exact pinned versions from uv.lock first
# (cached Docker layer; Linux automatically pulls CPU-only PyTorch via pyproject.toml).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application code, static UI, scripts, and synthetic hospital/KB datasets.
# Secrets (.env) are excluded by .dockerignore and injected only at runtime.
COPY app ./app
COPY static ./static
COPY scripts ./scripts
COPY data ./data
COPY docker-entrypoint.sh ./

RUN mkdir -p /app/logs /models \
    && sed -i "s/\r$//" docker-entrypoint.sh \
    && chmod +x docker-entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

ENTRYPOINT ["./docker-entrypoint.sh"]
