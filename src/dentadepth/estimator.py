"""DentaDepth — Depth Anything V2 Small relative depth estimation.

Weights: depth-anything/Depth-Anything-V2-Small-hf (Apache 2.0, ~99 MB)
Stored locally at: weights/depth_anything_v2_small/

Output is relative depth only — not 3D reconstruction, not clinical measurement.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

DEFAULT_WEIGHTS = Path("weights/depth_anything_v2_small")

BLOCKED_REASON = (
    "Pretrained Depth Anything V2 Small weights have not been downloaded. "
    "Authorization required to download from Hugging Face "
    "(depth-anything/Depth-Anything-V2-Small-hf, Apache 2.0). "
    "Additionally, transformers>=4.40 must be installed."
)


def estimate_depth(
    image: "np.ndarray",    # (H, W, 3) uint8 RGB
    image_id: int | str = 0,
    run_id: str = "",
    weights_path: Optional[str | Path] = None,
    device: str = "cuda",
) -> dict:
    """Estimate relative depth from a single RGB image.

    Returns inference contract dict with schema_version="1.0".
    depth_map is a (H×W) list of floats normalised to [0, 1] (relative only).
    Raises NotImplementedError if weights are absent.
    """
    path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
    if not path.exists():
        raise NotImplementedError(BLOCKED_REASON)

    from PIL import Image as PILImage
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    h, w = image.shape[:2]
    pil_img = PILImage.fromarray(image.astype(np.uint8))

    processor = AutoImageProcessor.from_pretrained(str(path))
    model = AutoModelForDepthEstimation.from_pretrained(str(path))

    _device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    model = model.to(_device).eval()
    if _device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # predicted_depth: (1, H', W') tensor — upscale to original size
    predicted_depth = outputs.predicted_depth  # (1, H', W')
    depth_up = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()   # (H, W) float32

    elapsed = time.perf_counter() - t0
    peak_mib = 0.0
    if _device.type == "cuda":
        peak_mib = torch.cuda.max_memory_allocated() / 2 ** 20

    # Normalise to [0, 1]
    d_min, d_max = float(depth_up.min()), float(depth_up.max())
    if d_max > d_min:
        depth_norm = ((depth_up - d_min) / (d_max - d_min)).tolist()
    else:
        depth_norm = depth_up.tolist()

    return {
        "schema_version": "1.0",
        "image_id": image_id,
        "run_id": run_id,
        "model_name": "depth_anything_v2_small",
        "model_version": "v2_small",
        "image_width": w,
        "image_height": h,
        "depth_map": depth_norm,
        "inference_seconds": round(elapsed, 3),
        "peak_allocated_mib": round(peak_mib, 1),
        "device_used": _device.type,
        "note": "depth_relative_experimental_not_clinical",
        "review_status": "pending_professional_review",
    }
