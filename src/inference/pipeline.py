"""Inference orchestration — runs all 7 modules in order."""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from .loader import store, DEVICE, WEIGHTS_DEPTH, CKPT_DETECT, CKPT_LESIONSEG
from .overlays import (
    build_specialist_overlay, build_patient_overlay,
    draw_depth_heatmap, image_to_b64,
)

LESION_RES  = 384   # must match training config
QUALITY_RES = 224


# ── Step helpers ──────────────────────────────────────────────────────────

def _run_quality_rules(pil_img: Image.Image) -> dict:
    from dentaquality.assessor import assess_quality
    result = assess_quality(pil_img)
    return asdict(result)


def _run_quality_mobilenet(pil_img: Image.Image) -> dict:
    """MobileNetV3 binary classifier (trained checkpoint)."""
    img = pil_img.convert("RGB").resize((QUALITY_RES, QUALITY_RES))
    t = TF.to_tensor(img)
    t = TF.normalize(t, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    with torch.inference_mode():
        logit = store.quality(t.unsqueeze(0).to(DEVICE))
        prob = torch.sigmoid(logit).item()
    return {"acceptable": prob >= 0.5, "confidence": round(prob, 4)}


def _run_toothseg(pil_img: Image.Image) -> list:
    """Mask R-CNN: returns list of instance dicts."""
    from pycocotools import mask as mask_api
    img_t = TF.to_tensor(pil_img.convert("RGB")).to(DEVICE)
    with torch.inference_mode():
        preds = store.toothseg([img_t])[0]
    instances = []
    for i, (box, score, mask) in enumerate(
            zip(preds["boxes"], preds["scores"], preds["masks"])):
        if score < 0.4:
            continue
        binary = (mask[0] >= 0.5).cpu().numpy().astype(np.uint8)
        encoded = mask_api.encode(np.asfortranarray(binary))
        encoded["counts"] = encoded["counts"].decode("ascii")
        instances.append({
            "instance_id": i + 1,
            "category": "tooth",
            "bbox": box.tolist(),
            "score": round(float(score), 4),
            "mask": encoded,
            "fdi": None,
        })
    return instances


def _run_lesionseg(pil_img: Image.Image) -> list:
    """UNet ResNet-34: returns list of lesion instance dicts."""
    from dentalesionseg.pipeline import predict
    # pipeline.predict expects a (C, H, W) tensor
    img_resized = pil_img.convert("RGB").resize((LESION_RES, LESION_RES))
    t = TF.to_tensor(img_resized)
    t = TF.normalize(t, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    result = predict(
        image=t,
        image_id=0,
        run_id="inference",
        model_version="lesion-v1-imagenet",
        device=DEVICE,
        threshold=0.5,
        weights_path=CKPT_LESIONSEG,
    )
    return [asdict(inst) for inst in result.instances]


def _run_detect(pil_img: Image.Image) -> list:
    """RF-DETR: returns list of detection dicts."""
    from dentadetect.pipeline import predict
    result = predict(
        image=pil_img,
        image_id=0,
        run_id="inference",
        checkpoint_path=CKPT_DETECT,
    )
    return [asdict(inst) for inst in result.instances]


def _run_depth(pil_img: Image.Image) -> Optional[dict]:
    """Depth Anything V2: returns depth_map or None on failure."""
    try:
        from dentadepth.estimator import estimate_depth
        arr = np.array(pil_img.convert("RGB"))
        return estimate_depth(arr, device=DEVICE, weights_path=WEIGHTS_DEPTH)
    except Exception as e:
        return {"blocked": True, "reason": str(e)}


def _run_fdi(tooth_instances: list, image_width: int,
             image_height: int, patient_age: int) -> list:
    """Assign FDI notation to each tooth instance."""
    from dentafdi.mapper import assign_fdi
    results = []
    for inst in tooth_instances:
        bbox = inst["bbox"]
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        fdi_result = assign_fdi(
            cx=cx, cy=cy,
            image_width=image_width,
            image_height=image_height,
            patient_age=patient_age,
        )
        inst["fdi"] = fdi_result.fdi_candidates[0] if fdi_result.fdi_candidates else None
        results.append({
            "instance_id": inst["instance_id"],
            "fdi": inst["fdi"],
            "dentition": fdi_result.dentition,
            "tooth_type": fdi_result.tooth_type,
            "quadrant": fdi_result.quadrant,
            "confidence": fdi_result.confidence,
        })
    return results


def _traffic_light(detect_instances: list, lesion_instances: list) -> str:
    """Patient-facing severity: green / yellow / red."""
    n_lesions = len(lesion_instances)
    n_detections = len(detect_instances)
    critical = {"caries", "ulcer", "missing teeth"}
    has_critical = any(
        (d.get("class_name") or "") in critical for d in detect_instances
    )
    if has_critical or n_lesions > 0 and n_detections >= 3:
        return "red"
    if n_lesions > 0 or n_detections >= 1:
        return "yellow"
    return "green"


# ── Main orchestrator ─────────────────────────────────────────────────────

def run_predict(
    pil_img: Image.Image,
    role: str = "specialist",
    patient_age: int = 10,
    visit_id: str = "visit-1",
    patient_id: Optional[str] = None,
) -> dict:
    t_start = time.perf_counter()
    w, h = pil_img.size

    # 1. Quality check (rules — always fast)
    quality_rules = _run_quality_rules(pil_img)

    # 2. MobileNetV3 quality gate
    quality_ml = _run_quality_mobilenet(pil_img)

    # Combined quality decision
    quality_ok = quality_rules["acceptable"] and quality_ml["acceptable"]
    quality_issues = quality_rules.get("issues", [])

    # For patient role: return early if photo unusable
    if role == "patient" and not quality_ok:
        return {
            "role": "patient",
            "quality_ok": False,
            "quality_message": f"Please retake the photo — {', '.join(quality_issues) if quality_issues else 'low quality'}.",
            "areas_of_concern": 0,
            "traffic_light": "grey",
            "overlay_image": image_to_b64(pil_img),
            "inference_ms": round((time.perf_counter() - t_start) * 1000),
        }

    # 3. Detection
    detect_instances = _run_detect(pil_img)

    # 4. Tooth segmentation
    tooth_instances = _run_toothseg(pil_img)

    # 5. Lesion segmentation
    lesion_instances = _run_lesionseg(pil_img)

    # 6. FDI notation per tooth
    fdi_assignments = _run_fdi(tooth_instances, w, h, patient_age)

    # 7. Depth (specialist only — slow on CPU)
    depth_result = _run_depth(pil_img) if role == "specialist" else None

    # 8. Build overlay
    if role == "specialist":
        overlay = build_specialist_overlay(
            pil_img, tooth_instances, lesion_instances, detect_instances)
        if depth_result and not depth_result.get("blocked") and "depth_map" in depth_result:
            overlay = draw_depth_heatmap(
                overlay, depth_result["depth_map"], w, h)
    else:
        overlay = build_patient_overlay(pil_img, lesion_instances, detect_instances)

    total_ms = round((time.perf_counter() - t_start) * 1000)

    # ── Patient response ──────────────────────────────────────────────────
    if role == "patient":
        n_concern = len(lesion_instances) + len(detect_instances)
        light = _traffic_light(detect_instances, lesion_instances)
        msg_map = {
            "green": "Everything looks good! Keep up the brushing.",
            "yellow": f"We found {n_concern} area{'s' if n_concern != 1 else ''} to check with your dentist.",
            "red": f"We found {n_concern} area{'s' if n_concern != 1 else ''} that need attention — please book an appointment soon.",
        }
        return {
            "role": "patient",
            "quality_ok": quality_ok,
            "quality_message": "Photo looks good!",
            "areas_of_concern": n_concern,
            "traffic_light": light,
            "message": msg_map[light],
            "overlay_image": image_to_b64(overlay),
            "inference_ms": total_ms,
        }

    # ── Specialist response ───────────────────────────────────────────────
    return {
        "role": "specialist",
        "quality": {
            "rules": quality_rules,
            "mobilenet": quality_ml,
            "acceptable": quality_ok,
        },
        "detections": {
            "count": len(detect_instances),
            "instances": detect_instances,
        },
        "tooth_segmentation": {
            "count": len(tooth_instances),
            "instances": tooth_instances,
        },
        "lesion_segmentation": {
            "count": len(lesion_instances),
            "instances": lesion_instances,
        },
        "fdi_assignments": fdi_assignments,
        "depth": depth_result,
        "overlay_image": image_to_b64(overlay),
        "inference_ms": total_ms,
        "academic_disclaimer": (
            "Academic prototype only. No clinical or pediatric validation. "
            "Not for diagnostic use. USIL — DentaIA Kids ML project."
        ),
    }
