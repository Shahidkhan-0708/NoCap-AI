FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so code changes do not bust the layer cache.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent.py config.py retrieval.py telemetry.py logging_config.py ./
COPY src ./src
COPY scripts ./scripts
COPY docs ./docs

# Index storage is a volume in production (see docs/DEPLOYMENT.md);
# create it owned by the non-root runtime user.
RUN useradd --create-home appuser \
    && mkdir -p /app/chat-engine-storage \
    && chown -R appuser:appuser /app
USER appuser

# Liveness only: readiness needs provider keys, which are injected at
# runtime and must not be baked into the image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python scripts/healthcheck.py --liveness || exit 1

CMD ["python", "agent.py", "start"]
