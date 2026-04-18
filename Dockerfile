# ── DataCleanOps — OpenEnv Docker image ──────────────────────────────────
# Runs both the FastAPI inference server (port 8000) and the Streamlit
# dashboard (port 8501) via a lightweight shell launcher.
#
# Build & run locally:
#   docker build -t datacleanops .
#   docker run -p 8000:8000 -p 8501:8501 datacleanops
#
# Hugging Face Spaces:
#   Spaces detects the Dockerfile automatically.
#   Tag the Space with `openenv` for discovery.
# ─────────────────────────────────────────────────────────────────────────

FROM python:3.10-slim

# ── system dependencies ────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── working directory ──────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies (cached layer) ────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── application code ───────────────────────────────────────────────────────
COPY . .

# ── create env package marker so imports resolve ───────────────────────────
RUN touch env/__init__.py

# ── ports ──────────────────────────────────────────────────────────────────
# 8000 → FastAPI  (OpenEnv inference / REST API)
# 8501 → Streamlit (interactive dashboard)
EXPOSE 8000 8501

# ── startup script ─────────────────────────────────────────────────────────
RUN printf '#!/bin/sh\n\
    set -e\n\
    echo "Starting DataCleanOps API on :8000 ..."\n\
    uvicorn inference:app --host 0.0.0.0 --port 8000 --workers 1 &\n\
    echo "Starting Streamlit dashboard on :8501 ..."\n\
    exec streamlit run ui_app.py \\\n\
    --server.port=8501 \\\n\
    --server.address=0.0.0.0 \\\n\
    --server.headless=true \\\n\
    --browser.gatherUsageStats=false\n\
    ' > /app/start.sh && chmod +x /app/start.sh

# ── health check hits the FastAPI liveness probe ───────────────────────────
HEALTHCHECK \
    --interval=20s \
    --timeout=8s \
    --start-period=15s \
    --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["/app/start.sh"]