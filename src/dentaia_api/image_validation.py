"""Image upload validation — size, format, pixel integrity."""
from __future__ import annotations

import io
import tempfile
import os
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import HTTPException, UploadFile

from .config import MAX_IMAGE_BYTES, MAX_IMAGE_DIM

_ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp",
}


async def validate_and_read(upload: UploadFile) -> np.ndarray:
    """
    Validate uploaded image and return an HxWx3 uint8 RGB numpy array.
    Raises HTTPException on any validation failure.
    Never logs image content.
    """
    # Content-type check (advisory — browsers may lie, so we also verify by parsing)
    ct = (upload.content_type or "").lower().split(";")[0].strip()
    if ct and ct not in _ALLOWED_CONTENT_TYPES and not ct.startswith("image/"):
        raise HTTPException(415, detail=f"Unsupported media type: {ct}")

    data = await upload.read()

    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, detail=f"Image exceeds {MAX_IMAGE_BYTES // (1024*1024)} MB limit")

    if len(data) == 0:
        raise HTTPException(400, detail="Empty file")

    # Open with Pillow (catches corrupt files and decompression bombs via size check)
    try:
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_DIM * MAX_IMAGE_DIM * 4  # decompression bomb guard
        pil = Image.open(io.BytesIO(data))
        pil.verify()  # detects truncated/corrupt files
        # Must re-open after verify() — it exhausts the file object
        pil = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, detail="Cannot identify image file")
    except Exception as exc:
        raise HTTPException(400, detail=f"Invalid image: {exc}")

    w, h = pil.size
    if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
        raise HTTPException(400, detail=f"Image dimensions {w}x{h} exceed {MAX_IMAGE_DIM}px limit")
    if w < 16 or h < 16:
        raise HTTPException(400, detail=f"Image too small: {w}x{h}")

    return np.array(pil, dtype=np.uint8)
