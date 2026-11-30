"""DentaQuality — image quality assessment using PIL and numpy.

Rule-based phase is fully operational. MobileNetV3-Small supervised classifier
is BLOCKED: requires a labeled quality dataset.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from PIL import Image


THRESHOLD_BLUR      = 50.0    # Laplacian variance; below → blurry
THRESHOLD_DARK      = 40.0    # mean brightness 0-255; below → too dark
THRESHOLD_BRIGHT    = 215.0   # mean brightness; above → overexposed
THRESHOLD_CONTRAST  = 25.0    # std of pixel values; below → low contrast


@dataclass
class QualityResult:
    schema_version: str = "1.0"
    image_id: int | str = 0
    run_id: str = ""
    model_name: str = "dentaquality_rules_v1"
    model_version: str = "rules"
    image_width: int = 0
    image_height: int = 0
    quality_score: float = 0.0   # 0.0–1.0; higher is better
    blur_score: float = 0.0      # Laplacian variance
    brightness: float = 0.0      # mean pixel value
    contrast: float = 0.0        # std of pixel values
    issues: List[str] = field(default_factory=list)
    acceptable: bool = False
    review_status: str = "pending_professional_review"
    inference_seconds: float = 0.0


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute Laplacian variance as a blur measure (pure numpy)."""
    # 3×3 discrete Laplacian kernel
    kernel = np.array([[0,  1, 0],
                       [1, -4, 1],
                       [0,  1, 0]], dtype=np.float32)
    h, w = gray.shape
    # pad by 1 with edge values
    padded = np.pad(gray.astype(np.float32), 1, mode="edge")
    lap = np.zeros_like(padded)
    for dy in range(3):
        for dx in range(3):
            lap[1:h+1, 1:w+1] += kernel[dy, dx] * padded[dy:dy+h, dx:dx+w]
    return float(np.var(lap[1:h+1, 1:w+1]))


def assess_quality(
    image: "np.ndarray | Image.Image",
    image_id: int | str = 0,
    run_id: str = "",
) -> QualityResult:
    """Assess image quality using rule-based metrics.

    Args:
        image: numpy array (H, W, 3) uint8 or PIL Image.
        image_id: identifier for the result contract.
        run_id: experiment run identifier.

    Returns:
        QualityResult with per-metric scores and an overall quality_score.
    """
    start = time.perf_counter()

    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"))
    else:
        arr = np.asarray(image)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)

    h, w = arr.shape[:2]
    gray = arr.mean(axis=-1)          # (H, W) float approximation

    blur_score  = _laplacian_variance(gray)
    brightness  = float(gray.mean())
    contrast    = float(gray.std())

    issues = []
    if blur_score < THRESHOLD_BLUR:
        issues.append("blurry")
    if brightness < THRESHOLD_DARK:
        issues.append("underexposed")
    if brightness > THRESHOLD_BRIGHT:
        issues.append("overexposed")
    if contrast < THRESHOLD_CONTRAST:
        issues.append("low_contrast")

    # Composite score: geometric mean of normalised components (clamped to [0,1])
    blur_norm       = min(blur_score   / (THRESHOLD_BLUR    * 4), 1.0)
    bright_norm     = 1.0 - abs(brightness - 127.5) / 127.5
    contrast_norm   = min(contrast / (THRESHOLD_CONTRAST * 4), 1.0)
    quality_score   = (blur_norm * max(bright_norm, 0.0) * contrast_norm) ** (1.0 / 3.0)

    elapsed = time.perf_counter() - start

    return QualityResult(
        image_id=image_id,
        run_id=run_id,
        image_width=w,
        image_height=h,
        quality_score=round(quality_score, 4),
        blur_score=round(blur_score, 4),
        brightness=round(brightness, 4),
        contrast=round(contrast, 4),
        issues=issues,
        acceptable=len(issues) == 0,
        inference_seconds=round(elapsed, 6),
    )
