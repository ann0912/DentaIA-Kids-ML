"""DentaDetect inference pipeline.

Wraps RF-DETR Small for dental pathology detection.
Outputs a DentaIA inference contract (schema_version 1.0).
Clinical validation: false. Not a clinical diagnostic tool.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import CLASS_NAMES, OPERATIONAL_THRESHOLD, RESOLUTION, build_model

SCHEMA_VERSION = "1.0"
REVIEW_STATUS = "pending_professional_review"


@dataclass
class DetectionInstance:
    bbox: list[float]          # [x1, y1, x2, y2] pixels
    score: float
    class_id: int
    class_name: str
    review_status: str = REVIEW_STATUS


@dataclass
class DetectResult:
    schema_version: str
    image_id: Any
    run_id: str
    image_width: int
    image_height: int
    threshold: float
    instances: list[DetectionInstance]
    inference_time_ms: float
    vram_mib: float
    review_status: str = REVIEW_STATUS
    clinical_validation: bool = False
    blocked: bool = False
    blocked_reason: str | None = None


def predict(
    image,
    image_id: Any = None,
    run_id: str = "default",
    threshold: float = OPERATIONAL_THRESHOLD,
    checkpoint_path: str | Path | None = None,
) -> DetectResult:
    """Run DentaDetect on a PIL Image or numpy array.

    Args:
        image: PIL.Image or np.ndarray (H,W,3) uint8
        image_id: identifier for the result
        run_id: experiment identifier
        threshold: detection confidence threshold (default 0.35)
        checkpoint_path: path to checkpoint_best_ema.pth
    """
    from PIL import Image as PILImage
    import numpy as np
    import torch

    if isinstance(image, np.ndarray):
        h, w = image.shape[:2]
        pil_img = PILImage.fromarray(image.astype(np.uint8))
    else:
        w, h = image.size
        pil_img = image

    t0 = time.perf_counter()
    try:
        model = build_model(checkpoint_path)
        detections = model.predict(pil_img, threshold=threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        vram = 0.0
        if torch.cuda.is_available():
            vram = torch.cuda.memory_allocated() / 2 ** 20

        instances = []
        if hasattr(detections, "xyxy") and len(detections.xyxy) > 0:
            for i in range(len(detections.xyxy)):
                bbox = detections.xyxy[i].tolist()
                score = float(detections.confidence[i])
                cls = int(detections.class_id[i])
                instances.append(DetectionInstance(
                    bbox=bbox,
                    score=score,
                    class_id=cls,
                    class_name=CLASS_NAMES.get(cls, f"class_{cls}"),
                ))

        return DetectResult(
            schema_version=SCHEMA_VERSION,
            image_id=image_id,
            run_id=run_id,
            image_width=w,
            image_height=h,
            threshold=threshold,
            instances=instances,
            inference_time_ms=round(elapsed_ms, 1),
            vram_mib=round(vram, 1),
        )

    except FileNotFoundError as exc:
        return DetectResult(
            schema_version=SCHEMA_VERSION,
            image_id=image_id,
            run_id=run_id,
            image_width=w if "w" in dir() else 0,
            image_height=h if "h" in dir() else 0,
            threshold=threshold,
            instances=[],
            inference_time_ms=0.0,
            vram_mib=0.0,
            blocked=True,
            blocked_reason=str(exc),
        )
