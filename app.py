"""DentaIA Kids ML — FastAPI inference server.

Run locally:
    .venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /health          — server + model status
    POST /predict         — run full 7-module pipeline
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

sys.path.insert(0, str(Path(__file__).parent / "src"))

from inference.loader import store
from inference.pipeline import run_predict


# ── Startup / shutdown ────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    store.load_all()   # load all 3 checkpoints once
    yield


app = FastAPI(
    title="DentaIA Kids ML",
    description=(
        "Academic pediatric dental analysis API. "
        "7 modules: quality, detection, tooth segmentation, lesion segmentation, "
        "depth, FDI notation, growth tracking. "
        "No clinical validation. USIL academic project."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # restrict to your Vercel domain in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Health check ──────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": store.device,
        "models": {
            "toothseg":  store.toothseg  is not None,
            "lesionseg": store.lesionseg is not None,
            "quality":   store.quality   is not None,
        },
    }


# ── Main predict endpoint ─────────────────────────────────────────────────
@app.post("/predict")
async def predict(
    photo: UploadFile = File(..., description="Intraoral photo (JPEG / PNG)"),
    role: str = Form("specialist",
                     description="'patient' (friendly view) or 'specialist' (full clinical view)"),
    patient_age: int = Form(10, description="Patient age in years (used for FDI deciduous vs permanent)"),
    visit_id: str = Form("visit-1", description="Visit identifier for growth tracking"),
    patient_id: Optional[str] = Form(None, description="Patient ID for longitudinal tracking"),
):
    """Run the full DentaIA 7-module pipeline on a single intraoral photo.

    Returns JSON with annotated results and a base64-encoded overlay image.

    **Role: patient** — friendly traffic-light result, soft overlays, no scores.
    **Role: specialist** — full JSON with masks, boxes, FDI labels, depth, scores.
    """
    if role not in ("patient", "specialist"):
        raise HTTPException(status_code=422, detail="role must be 'patient' or 'specialist'")

    if not photo.content_type.startswith("image/"):
        raise HTTPException(status_code=422, detail="Uploaded file must be an image")

    contents = await photo.read()
    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=422, detail="Cannot decode image")

    result = run_predict(
        pil_img=pil_img,
        role=role,
        patient_age=patient_age,
        visit_id=visit_id,
        patient_id=patient_id,
    )
    return result
