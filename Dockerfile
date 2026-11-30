# DentaIA Kids ML API — Inference service
#
# GPU variant (recommended for production):
#   Build with: --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
#   Requires: nvidia-container-toolkit on host, CUDA 12.6 driver
#
# CPU variant (testing / no GPU):
#   Build with: --build-arg BASE_IMAGE=python:3.11-slim  (default)
#   For CPU torch: set TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu in build args
#
# Weights are NOT included in the image.
# Mount at runtime: -v /your/weights:/weights
# Set env: DENTAIA_RUNS_DIR=/weights/runs
#
# Usage:
#   docker build --tag dentaia-kids-api:latest .
#   docker run --rm -p 8000:8000 \
#     -e DENTAIA_API_KEY=your-key \
#     -e DENTAIA_RUNS_DIR=/weights/runs \
#     -v /path/to/DentaIA-runs:/weights/runs \
#     -v /path/to/weights:/weights/depth \
#     dentaia-kids-api:latest

ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

WORKDIR /app

# System deps for OpenCV / PIL
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Build args for torch variant
# CPU:  --build-arg TORCH_VARIANT=cpu  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
# CUDA: --build-arg TORCH_VARIANT=cu126 --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 (default)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ARG TORCH_VARIANT=cu126

# Install torch first (largest package — benefits from layer cache)
COPY requirements_api.txt .
RUN pip install --no-cache-dir \
    "torch==2.14.1+${TORCH_VARIANT}" \
    "torchvision==0.29.1+${TORCH_VARIANT}" \
    --index-url ${TORCH_INDEX_URL} && \
    pip install --no-cache-dir -r requirements_api.txt \
    --extra-index-url ${TORCH_INDEX_URL}

# pycocotools
RUN pip install --no-cache-dir pycocotools

# Copy source only — no datasets, no checkpoints, no .env, no training scripts
COPY src/ src/
COPY scripts/serve.py scripts/serve.py

# Non-root user
RUN useradd -m -u 1000 dentaia
USER dentaia

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s \
    CMD curl -f http://localhost:8000/health/live || exit 1

CMD ["python", "scripts/serve.py", "--host", "0.0.0.0", "--port", "8000"]
