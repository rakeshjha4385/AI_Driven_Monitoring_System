# =============================================================================
#  Multi-stage Dockerfile — AI-Driven Monitoring System
#  Stage 1: builder  — installs Python deps into a clean prefix
#  Stage 2: runtime  — lean image, non-root user, no build tools
# =============================================================================

# ---- Stage 1: builder -------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps needed only at build time
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy only dependency manifest first (better layer caching)
COPY requirements.txt .

# Install into an isolated prefix so we can copy it cleanly
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ---- Stage 2: runtime -------------------------------------------------------
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="AI-Driven Monitoring System" \
      org.opencontainers.image.description="MTech AI/ML Dissertation — Semester 4" \
      org.opencontainers.image.source="https://github.com/YOUR_ORG/ai-monitoring-system"

# Runtime system libs (libgomp for scikit-learn / OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Non-root user for security
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

# Copy project source
COPY --chown=appuser:appgroup . .

# Create runtime directories
RUN mkdir -p data/processed data/raw data/drift_reference logs mlruns \
    && chown -R appuser:appgroup data logs mlruns

USER appuser

# Environment defaults (overridden by docker-compose / k8s env vars)
ENV ENV=dev \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_TRACKING_URI=sqlite:///mlflow.db

# Health-check — confirms Streamlit is responding
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

EXPOSE 8501

# Default: run the pipeline (overridden in docker-compose for dashboard mode)
CMD ["python", "src/main.py"]
