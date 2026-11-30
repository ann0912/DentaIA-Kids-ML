"""DentaIA Kids ML — FastAPI service."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from .auth import verify_token
from .config import (
    CORS_ORIGINS,
    DEPLOYMENT_PROFILE,
    ENABLE_DEPTH,
    ENABLE_LESIONSEG,
    GPU_CONCURRENCY_LIMIT,
)
from .image_validation import validate_and_read
from .models import (
    AnalyzeRequest,
    AnalyzeResponse,
    ModelVersionInfo,
    pipeline_result_to_response,
)

# ---------------------------------------------------------------------------
# Logging — never log image data or secrets
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("dentaia.api")


# ---------------------------------------------------------------------------
# Model version helper
# ---------------------------------------------------------------------------

def _sha256_prefix(path: str, n: int = 8) -> Optional[str]:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _build_model_versions(pipeline) -> list:
    from dentaia_pipeline.pipeline import (
        CKPT_DETECT, CKPT_LESIONSEG, CKPT_QUALITY, CKPT_TOOTHSEG, WEIGHTS_DEPTH,
    )
    entries = [
        ModelVersionInfo(
            module="dentatoothseg",
            enabled=pipeline._toothseg is not None,
            run_id="iop-v2-imagenet",
            sha256_prefix=_sha256_prefix(CKPT_TOOTHSEG),
            checkpoint_name=Path(CKPT_TOOTHSEG).name,
        ),
        ModelVersionInfo(
            module="dentalesionseg",
            enabled=pipeline._lesionseg is not None,
            run_id="lesion-v1-imagenet",
            sha256_prefix=_sha256_prefix(CKPT_LESIONSEG) if ENABLE_LESIONSEG else None,
            checkpoint_name=Path(CKPT_LESIONSEG).name if ENABLE_LESIONSEG else None,
        ),
        ModelVersionInfo(
            module="dentaquality_nn",
            enabled=pipeline._quality_nn is not None,
            run_id="quality-v1-imagenet",
            sha256_prefix=_sha256_prefix(CKPT_QUALITY),
            checkpoint_name=Path(CKPT_QUALITY).name,
        ),
        ModelVersionInfo(
            module="dentadetect",
            enabled=pipeline._detect_model is not None,
            run_id="pretrained-rfdetr-small",
            sha256_prefix=_sha256_prefix(CKPT_DETECT),
            checkpoint_name=Path(CKPT_DETECT).name,
        ),
        ModelVersionInfo(
            module="dentadepth",
            enabled=ENABLE_DEPTH,
            run_id="depth-anything-v2-small",
            sha256_prefix=None,
            checkpoint_name="model.safetensors",
        ),
        ModelVersionInfo(module="dentafdi", enabled=True, run_id="rules-fdi-v1",
                         sha256_prefix=None, checkpoint_name=None),
        ModelVersionInfo(module="dentagrowth", enabled=True, run_id="rules-growth-v1",
                         sha256_prefix=None, checkpoint_name=None),
    ]
    return entries


# ---------------------------------------------------------------------------
# Lifespan — load pipeline once
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading DentaIA pipeline (profile=%s, lesionseg=%s, depth=%s)",
                DEPLOYMENT_PROFILE, ENABLE_LESIONSEG, ENABLE_DEPTH)
    from dentaia_pipeline.pipeline import DentaiaPipeline
    pipeline = DentaiaPipeline(
        enable_lesionseg=ENABLE_LESIONSEG,
        enable_depth=ENABLE_DEPTH,
    )
    app.state.pipeline = pipeline
    app.state.model_versions = _build_model_versions(pipeline)
    app.state.gpu_semaphore = asyncio.Semaphore(GPU_CONCURRENCY_LIMIT)
    app.state.ready = True
    logger.info("Pipeline ready. Load errors: %s", pipeline._errors_at_load or "none")
    yield
    app.state.ready = False
    logger.info("DentaIA API shutdown")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="DentaIA Kids ML API",
    version="1.0.0",
    description="Prototype ML inference service. NOT for clinical use.",
    docs_url="/docs",
    redoc_url=None,
    lifespan=lifespan,
)

if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health/live", tags=["health"])
async def liveness():
    return {"status": "ok"}


@app.get("/health/ready", tags=["health"])
async def readiness(request: Request):
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(503, detail="Models not loaded")
    return {"status": "ready", "models_loaded": True}


@app.get("/v1/models", tags=["models"])
async def list_models(request: Request, _token: str = Depends(verify_token)):
    versions = getattr(request.app.state, "model_versions", [])
    # Never expose absolute paths
    return {
        "schema_version": "1.0",
        "deployment_profile": DEPLOYMENT_PROFILE,
        "models": [v.model_dump() for v in versions],
    }


@app.post("/v1/analyze", response_model=AnalyzeResponse, tags=["inference"])
async def analyze(
    request: Request,
    image: UploadFile = File(..., description="Intraoral photograph (JPEG/PNG/WEBP/BMP, max 20 MB)"),
    request_data: str = Form("{}", description="JSON-encoded AnalyzeRequest fields"),
    _token: str = Depends(verify_token),
):
    run_id = str(uuid.uuid4())
    t_total = time.perf_counter()

    # Parse request metadata
    try:
        req = AnalyzeRequest.model_validate_json(request_data)
    except Exception as exc:
        raise HTTPException(422, detail=f"Invalid request_data JSON: {exc}")

    # Validate image
    image_array = await validate_and_read(image)

    pipeline = request.app.state.pipeline
    model_versions = request.app.state.model_versions

    # GPU concurrency gate
    async with request.app.state.gpu_semaphore:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: pipeline.run(
                image_array,
                patient_age=req.age or 10,
                patient_id=None,  # do not persist patient data from API calls
                visit_date=None,
                include_depth=req.include_depth and ENABLE_DEPTH,
                quality_mode=req.analysis_mode if req.analysis_mode in ("strict", "experimental") else "experimental",
            ),
        )

    total_ms = round((time.perf_counter() - t_total) * 1000, 1)
    result.processing_time_ms["total"] = total_ms

    logger.info(
        "run_id=%s image_id=%s teeth=%d detections=%d partial=%s total_ms=%s",
        run_id, req.image_id, len(result.tooth_instances),
        len(result.detect_instances), result.partial_result, total_ms,
    )

    return pipeline_result_to_response(result, run_id=run_id,
                                        image_id=req.image_id,
                                        model_versions=model_versions)


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def generic_handler(request: Request, exc: Exception):
    logger.error("Unhandled error: %s", exc, exc_info=False)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
