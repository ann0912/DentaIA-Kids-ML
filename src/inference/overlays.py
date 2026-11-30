"""PIL-based overlay drawing for inference results."""
from __future__ import annotations

import base64
import io
import random
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Tooth colors (semi-transparent RGBA)
TOOTH_COLORS = [
    (100, 180, 255, 100), (100, 255, 180, 100), (255, 200, 100, 100),
    (200, 100, 255, 100), (100, 255, 100, 100), (255, 100, 200, 100),
    (150, 220, 255, 100), (255, 220, 150, 100),
]

LESION_COLOR = (255, 60, 60, 140)       # red-orange for lesions
DETECT_COLORS = {
    "caries":          "#FF4444",
    "calculus":        "#FFB844",
    "gingivitis":      "#FF6B9D",
    "missing teeth":   "#888888",
    "tooth_discolation": "#AA66CC",
    "ulcer":           "#FF8800",
}
DEPTH_CMAP = "plasma"   # used as label; actual colormap applied in numpy


def _try_font(size: int = 14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_tooth_masks(base: Image.Image, instances: list) -> Image.Image:
    """Draw semi-transparent tooth instance masks from DentaToothSeg."""
    from pycocotools import mask as mask_api
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for i, inst in enumerate(instances):
        color = TOOTH_COLORS[i % len(TOOTH_COLORS)]
        encoded = inst.get("mask") or inst.mask
        if isinstance(encoded, dict):
            rle = {k: v.encode("ascii") if isinstance(v, str) else v
                   for k, v in encoded.items()}
            m = mask_api.decode(rle).astype(bool)
        else:
            continue
        # Draw mask pixels
        mask_img = Image.fromarray((m * color[3]).astype(np.uint8), "L")
        color_layer = Image.new("RGBA", base.size, color[:3] + (0,))
        color_layer.putalpha(mask_img)
        overlay = Image.alpha_composite(overlay, color_layer)
        # Draw FDI label at centroid
        ys, xs = np.where(m)
        if len(xs):
            cx, cy = int(xs.mean()), int(ys.mean())
            fdi = inst.get("fdi") or (inst.fdi if hasattr(inst, "fdi") else None)
            label = str(fdi) if fdi else f"T{i+1}"
            d = ImageDraw.Draw(overlay)
            d.text((cx - 8, cy - 7), label, fill=(255, 255, 255, 230),
                   font=_try_font(13))
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def draw_lesion_mask(base: Image.Image, mask_encoded: dict) -> Image.Image:
    """Draw semi-transparent red lesion mask from DentaLesionSeg."""
    from pycocotools import mask as mask_api
    rle = {k: v.encode("ascii") if isinstance(v, str) else v
           for k, v in mask_encoded.items()}
    m = mask_api.decode(rle).astype(bool)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    mask_img = Image.fromarray((m * LESION_COLOR[3]).astype(np.uint8), "L")
    color_layer = Image.new("RGBA", base.size, LESION_COLOR[:3] + (0,))
    color_layer.putalpha(mask_img)
    overlay = Image.alpha_composite(overlay, color_layer)
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def draw_detections(base: Image.Image, instances: list) -> Image.Image:
    """Draw bounding boxes + labels from DentaDetect."""
    img = base.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _try_font(13)
    for inst in instances:
        bbox = inst.get("bbox") if isinstance(inst, dict) else inst.bbox
        name = inst.get("class_name") if isinstance(inst, dict) else inst.class_name
        score = inst.get("score") if isinstance(inst, dict) else inst.score
        color = DETECT_COLORS.get(name, "#FFFFFF")
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label = f"{name} {score:.0%}"
        draw.rectangle([x1, y1 - 16, x1 + len(label) * 7, y1], fill=color)
        draw.text((x1 + 2, y1 - 15), label, fill="white", font=font)
    return img


def draw_depth_heatmap(base: Image.Image, depth_map: list,
                       width: int, height: int) -> Image.Image:
    """Blend depth heatmap over the base image."""
    arr = np.array(depth_map, dtype=np.float32).reshape(height, width)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
    # Simple plasma-like colormap: blue → cyan → yellow → red
    r = np.clip(arr * 2 - 0.5, 0, 1)
    g = np.clip(1 - np.abs(arr - 0.5) * 2, 0, 1)
    b = np.clip(1 - arr * 2, 0, 1)
    heatmap = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heatmap).resize(base.size, Image.BILINEAR)
    return Image.blend(base.convert("RGB"), heatmap_img, alpha=0.4)


def image_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def build_specialist_overlay(
    base: Image.Image,
    tooth_instances: list,
    lesion_instances: list,
    detect_instances: list,
) -> Image.Image:
    img = base.copy()
    if tooth_instances:
        img = draw_tooth_masks(img, tooth_instances)
    if lesion_instances:
        for inst in lesion_instances:
            mask = inst.get("mask") if isinstance(inst, dict) else inst.mask
            if mask:
                img = draw_lesion_mask(img, mask)
    if detect_instances:
        img = draw_detections(img, detect_instances)
    return img


def build_patient_overlay(
    base: Image.Image,
    lesion_instances: list,
    detect_instances: list,
) -> Image.Image:
    """Patient view: softer overlay, no technical labels."""
    img = base.copy()
    if lesion_instances:
        for inst in lesion_instances:
            mask = inst.get("mask") if isinstance(inst, dict) else inst.mask
            if mask:
                img = draw_lesion_mask(img, mask)
    # For patients: draw soft circles instead of hard boxes
    if detect_instances:
        draw = ImageDraw.Draw(img.convert("RGBA"))
        d = ImageDraw.Draw(img)
        for inst in detect_instances:
            bbox = inst.get("bbox") if isinstance(inst, dict) else inst.bbox
            x1, y1, x2, y2 = bbox
            d.ellipse([x1, y1, x2, y2], outline="#FF6B6B", width=3)
    return img
