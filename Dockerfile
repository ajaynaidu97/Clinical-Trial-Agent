# syntax=docker/dockerfile:1

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Install system deps (add as needed for specific libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
 && rm -rf /var/lib/apt/lists/*

# Copy only requirements first for better caching if present
COPY requirements.txt /app/requirements.txt

# Install Python dependencies if requirements exists; otherwise install minimal runtime deps
RUN if [ -f /app/requirements.txt ]; then \
      pip install --upgrade pip && pip install -r /app/requirements.txt; \
    else \
      pip install --upgrade pip && pip install \
        fastapi \
        "uvicorn[standard]" \
        python-dotenv \
        orjson; \
    fi

# Copy application source
COPY . /app

# Expose FastAPI port
EXPOSE 8000

# Default command: run API
CMD ["uvicorn", "clinical_trial_ai.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]


