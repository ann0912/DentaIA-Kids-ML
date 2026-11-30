"""DentaLesionSeg inference pipeline.

BLOCKED: no trained weights exist. build_model() returns a randomly initialised
network. predict() is structurally complete but outputs are not clinically meaningful.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
from pycocotools import mask as mask_api

from .model import build_model


class LesionStatus:
    PENDING  = "pending_professional_review"
    BLOCKED  = "model_not_trained"


@dataclass
class LesionInstance:
    instance_id: int
    category: str
    bbox: List[float]
    score: float
    mask: dict        # RLE dict
    fdi: Optional[str]
    review_status: str


@dataclass
class LesionResult:
    schema_version: str
    image_id: int | str
    run_id: str
    model_name: str
    model_version: str
    image_width: int
    image_height: int
    instances: List[LesionInstance]
    inference_seconds: float
    peak_allocated_mib: float
    blocked: bool
    blocked_reason: Optional[str]


BLOCKED_REASON = "No trained weights: requires a dataset of verified lesion masks and a completed training run."

_model_cache: Optional[torch.nn.Module] = None


def _encode_mask(mask_tensor: torch.Tensor) -> dict:
    arr = np.asfortranarray(mask_tensor.cpu().numpy().astype(np.uint8))
    encoded = mask_api.encode(arr)
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def predict(
    image: torch.Tensor,
    image_id: int | str,
    run_id: str,
    model_version: str = "untrained",
    device: str = "cpu",
    threshold: float = 0.5,
    weights_path: Optional[str] = None,
) -> LesionResult:
    """Run lesion segmentation on a single (C, H, W) image tensor.

    If weights_path is None the model is randomly initialised; outputs carry
    blocked=True and review_status=BLOCKED.
    """
    global _model_cache
    if _model_cache is None:
        _model_cache = build_model(num_classes=1).eval().to(device)
        if weights_path is not None:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            _model_cache.load_state_dict(state["model"])

    _, h, w = image.shape
    start = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        logits = _model_cache(image.unsqueeze(0).to(device))   # (1, 1, H, W)

    elapsed = time.perf_counter() - start
    peak_mib = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0

    prob = torch.sigmoid(logits[0, 0])          # (H, W)
    binary_mask = (prob >= threshold).cpu()

    blocked = weights_path is None
    instances = []
    if binary_mask.any():
        encoded = _encode_mask(binary_mask)
        bbox = mask_api.toBbox(encoded).tolist()
        instances.append(LesionInstance(
            instance_id=1,
            category="lesion",
            bbox=bbox,
            score=float(prob.max()),
            mask=encoded,
            fdi=None,
            review_status=LesionStatus.BLOCKED if blocked else LesionStatus.PENDING,
        ))

    return LesionResult(
        schema_version="1.0",
        image_id=image_id,
        run_id=run_id,
        model_name="unet_resnet34",
        model_version=model_version,
        image_width=w,
        image_height=h,
        instances=instances,
        inference_seconds=elapsed,
        peak_allocated_mib=peak_mib,
        blocked=blocked,
        blocked_reason=BLOCKED_REASON if blocked else None,
    )
