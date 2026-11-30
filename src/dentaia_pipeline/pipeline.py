"""DentaIA Kids — central multimodel inference pipeline.

Loads all 7 modules once at construction; runs them in order per image.
All neural modules use torch.no_grad() and model.eval().
If any module fails, its error is recorded and partial_result=True is set.

NOT for clinical use. No pediatric or clinical validation.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

# ---------------------------------------------------------------------------
# Checkpoint paths — override with env vars for deployment
# ---------------------------------------------------------------------------
_RUNS_DIR = os.getenv("DENTAIA_RUNS_DIR", "D:/DentaIA-runs")

CKPT_TOOTHSEG  = os.getenv("CKPT_TOOTHSEG",  f"{_RUNS_DIR}/iop-v2-imagenet/step-006200.pt")
CKPT_LESIONSEG = os.getenv("CKPT_LESIONSEG", f"{_RUNS_DIR}/lesion-v1-imagenet/epoch-0050.pt")
CKPT_QUALITY   = os.getenv("CKPT_QUALITY",   f"{_RUNS_DIR}/quality-v1-imagenet/epoch-0025.pt")
CKPT_DETECT    = os.getenv("CKPT_DETECT",    "runs/dentadetect/pretrained/checkpoint_best_ema.pth")
WEIGHTS_DEPTH  = os.getenv("WEIGHTS_DEPTH",  "weights/depth_anything_v2_small")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUALITY_RES = 224
LESION_RES  = 384
TOOTH_SCORE_THRESH = 0.4
FDI_SCORE_THRESH   = 0.3
SPATIAL_IOU_THRESH = 0.1
SPATIAL_CONTAIN_THRESH = 0.5
SPATIAL_HARD_MIN_IOU = 0.05
LESION_MIN_AREA_PX = 50       # min connected component area (pixels²) to report
DETECT_THRESHOLD = 0.35

# Lesion classes that do not require tooth association
_NO_TOOTH_ASSOC_CLASSES = {"ulcer", "gingivitis", "missing_teeth", "missing teeth"}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Output of one pipeline run."""
    image_width: int
    image_height: int
    quality_rules: Optional[dict] = None
    quality_nn: Optional[dict] = None          # structured v2.0 quality dict
    quality_acceptable: bool = True
    tooth_instances: List[dict] = field(default_factory=list)
    detect_instances: List[dict] = field(default_factory=list)
    lesion_mask: Optional[dict] = None         # raw binary COCO mask
    lesion_findings: List[dict] = field(default_factory=list)  # merged RF-DETR + U-Net regions
    spatial_associations: List[dict] = field(default_factory=list)
    fdi_assignments: List[dict] = field(default_factory=list)
    depth: Optional[dict] = None
    growth_summary: Optional[dict] = None
    partial_result: bool = False
    errors: Dict[str, str] = field(default_factory=dict)
    processing_time_ms: Dict[str, float] = field(default_factory=dict)
    academic_disclaimer: str = (
        "Academic prototype only. No clinical or pediatric validation. "
        "Not for diagnostic use. DentaIA Kids ML project."
    )


# ---------------------------------------------------------------------------
# Spatial association helpers
# ---------------------------------------------------------------------------

def _box_iou(a: list, b: list) -> float:
    """IoU between two [x1,y1,x2,y2] boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _box_containment(det: list, tooth: list) -> float:
    """Fraction of det box area contained within tooth box."""
    ix1 = max(det[0], tooth[0]); iy1 = max(det[1], tooth[1])
    ix2 = min(det[2], tooth[2]); iy2 = min(det[3], tooth[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    det_area = max(0.0, det[2] - det[0]) * max(0.0, det[3] - det[1])
    return inter / det_area if det_area > 0 else 0.0


def _associate_to_teeth(
    findings: list,
    tooth_instances: list,
    iou_thresh: float = SPATIAL_IOU_THRESH,
    contain_thresh: float = SPATIAL_CONTAIN_THRESH,
    hard_min_iou: float = SPATIAL_HARD_MIN_IOU,
) -> list:
    """
    For each finding (RF-DETR detection or U-Net region), find candidate teeth.
    Uses IoU OR containment ratio. Returns list of association dicts.
    """
    associations = []
    for finding in findings:
        finding_id = finding.get("finding_id") or finding.get("instance_id") or finding.get("id")
        det_box = finding.get("bbox")
        label = str(finding.get("label") or finding.get("class_name") or finding.get("source") or "").lower().strip()
        source = finding.get("source", "rfdetr")

        # Soft-tissue classes: no tooth association needed
        if label in _NO_TOOTH_ASSOC_CLASSES:
            associations.append({
                "finding_id": finding_id,
                "label": label,
                "source": source,
                "tooth_instance_id": None,
                "tooth_candidates": [],
                "iou": None,
                "containment": None,
                "association_type": "not_applicable",
            })
            continue

        if not det_box:
            continue

        candidates = []
        for tooth in tooth_instances:
            t_box = tooth.get("bbox")
            if not t_box:
                continue
            iou = _box_iou(det_box, t_box)
            cont = _box_containment(det_box, t_box)
            if iou < hard_min_iou and cont < 0.3:
                continue
            if iou >= iou_thresh or cont >= contain_thresh:
                candidates.append({
                    "tooth_instance_id": tooth.get("instance_id"),
                    "iou": round(iou, 4),
                    "containment": round(cont, 4),
                })

        if not candidates:
            # U-Net binary findings without class → soft tissue
            assoc_type = "soft_tissue_finding" if source == "unet" else "unassigned"
            associations.append({
                "finding_id": finding_id,
                "label": label,
                "source": source,
                "tooth_instance_id": None,
                "tooth_candidates": [],
                "iou": None,
                "containment": None,
                "association_type": assoc_type,
            })
        elif len(candidates) == 1:
            c = candidates[0]
            associations.append({
                "finding_id": finding_id,
                "label": label,
                "source": source,
                "tooth_instance_id": c["tooth_instance_id"],
                "tooth_candidates": candidates,
                "iou": c["iou"],
                "containment": c["containment"],
                "association_type": "assigned",
            })
        else:
            candidates.sort(key=lambda x: x["iou"] + x["containment"], reverse=True)
            associations.append({
                "finding_id": finding_id,
                "label": label,
                "source": source,
                "tooth_instance_id": candidates[0]["tooth_instance_id"],
                "tooth_candidates": candidates,
                "iou": candidates[0]["iou"],
                "containment": candidates[0]["containment"],
                "association_type": "ambiguous",
            })
    return associations


def _extract_lesion_regions(binary_mask_np: np.ndarray, min_area: int = LESION_MIN_AREA_PX) -> list:
    """Extract connected components from binary mask (H×W uint8).

    Returns list of region dicts with bbox [x1,y1,x2,y2] and area.
    """
    try:
        from scipy import ndimage as ndi
    except ImportError:
        return []

    labeled, n_labels = ndi.label(binary_mask_np)
    regions = []
    for lbl in range(1, n_labels + 1):
        region = labeled == lbl
        area = int(region.sum())
        if area < min_area:
            continue
        rows = np.where(region.any(axis=1))[0]
        cols = np.where(region.any(axis=0))[0]
        y1, y2 = int(rows.min()), int(rows.max())
        x1, x2 = int(cols.min()), int(cols.max())
        regions.append({"bbox": [x1, y1, x2, y2], "area": area})
    return regions


def _fdi_positions_for_arch(
    arch_teeth: list,
    arch_name: str,
    image_width: int,
    image_height: int,
    patient_age: Optional[int],
) -> list:
    """Sort teeth by x-position and assign FDI with correct spatial indices."""
    from dentafdi.mapper import assign_fdi

    if not arch_teeth:
        return []

    # Sort left→right by bbox center_x (image left = patient right for frontal view)
    sorted_teeth = sorted(arch_teeth, key=lambda t: (t["bbox"][0] + t["bbox"][2]) / 2)
    n = len(sorted_teeth)
    assignments = []
    for pos_idx, inst in enumerate(sorted_teeth):
        b = inst["bbox"]  # [x1, y1, x2, y2]
        bbox_xywh = [b[0], b[1], b[2] - b[0], b[3] - b[1]]
        try:
            fdi_r = assign_fdi(
                instance_id=inst["instance_id"],
                bbox=bbox_xywh,
                image_width=image_width,
                image_height=image_height,
                arch_position=pos_idx,
                total_in_arch=n,
                arch=arch_name,
                patient_age=patient_age,
            )
        except Exception:
            continue

        # Detect duplicate FDI candidates across the arch
        primary = fdi_r.fdi_candidates[0] if fdi_r.fdi_candidates else None
        assignments.append({
            "instance_id": inst["instance_id"],
            "fdi": primary,
            "fdi_candidates": fdi_r.fdi_candidates,
            "dentition": fdi_r.dentition,
            "tooth_type": fdi_r.tooth_type,
            "quadrant": fdi_r.quadrant,
            "confidence": fdi_r.confidence,
            "review_status": fdi_r.review_status,
            "arch": arch_name,
            "arch_position": pos_idx,
            "arch_total": n,
        })
    return assignments


def _check_fdi_duplicates(assignments: list) -> list:
    """Mark assignments with duplicate primary FDI as ambiguous."""
    from collections import Counter
    fdi_counts = Counter(a["fdi"] for a in assignments if a["fdi"])
    for a in assignments:
        if a["fdi"] and fdi_counts[a["fdi"]] > 1:
            a["confidence"] = round(a["confidence"] * 0.5, 3)
            if "ambiguous" not in a.get("review_status", ""):
                a["review_status"] = "ambiguous_pending_professional_review"
    return assignments


# ---------------------------------------------------------------------------
# Pipeline class — loads models once at init
# ---------------------------------------------------------------------------

class DentaiaPipeline:
    """
    Load all 7 DentaIA modules once and serve per-image predictions.
    Instantiate once at server/app startup; call run() per image.
    """

    def __init__(
        self,
        device: str = DEVICE,
        enable_lesionseg: bool = True,
        enable_depth: bool = True,
    ):
        self.device = device
        self._enable_lesionseg = enable_lesionseg
        self._enable_depth = enable_depth
        self._toothseg = None
        self._lesionseg = None
        self._quality_nn = None
        self._detect_model = None   # RF-DETR loaded once at init
        self._errors_at_load: Dict[str, str] = {}
        self._load_models()

    def _load_models(self) -> None:
        import sys
        src = str(Path(__file__).parent.parent)
        if src not in sys.path:
            sys.path.insert(0, src)

        # DentaToothSeg
        try:
            from dentatoothseg.model import build_model as _ts_build
            cfg = {"resolution": 800, "detections_per_image": 100, "initialization": "imagenet"}
            m = _ts_build(cfg)
            if Path(CKPT_TOOTHSEG).exists():
                state = torch.load(CKPT_TOOTHSEG, map_location="cpu", weights_only=True)
                m.load_state_dict(state["model"])
            else:
                self._errors_at_load["dentatoothseg"] = f"checkpoint not found: {CKPT_TOOTHSEG}"
            m.eval().to(self.device)
            self._toothseg = m
        except Exception as e:
            self._errors_at_load["dentatoothseg"] = str(e)

        # DentaLesionSeg — disabled in deployment profile by default
        if self._enable_lesionseg:
            try:
                from dentalesionseg.model import build_model as _ls_build
                m = _ls_build(num_classes=1, pretrained_encoder=False)
                if Path(CKPT_LESIONSEG).exists():
                    state = torch.load(CKPT_LESIONSEG, map_location="cpu", weights_only=True)
                    m.load_state_dict(state["model"])
                else:
                    self._errors_at_load["dentalesionseg"] = f"checkpoint not found: {CKPT_LESIONSEG}"
                m.eval().to(self.device)
                self._lesionseg = m
            except Exception as e:
                self._errors_at_load["dentalesionseg"] = str(e)
        else:
            self._errors_at_load["dentalesionseg"] = "disabled in deployment profile (unverified license)"

        # DentaQuality MobileNetV3
        try:
            from dentaquality.train_pipeline import build_mobilenet
            m = build_mobilenet(pretrained=False)
            if Path(CKPT_QUALITY).exists():
                state = torch.load(CKPT_QUALITY, map_location="cpu", weights_only=True)
                m.load_state_dict(state["model"])
            else:
                self._errors_at_load["dentaquality_nn"] = f"checkpoint not found: {CKPT_QUALITY}"
            m.eval().to(self.device)
            self._quality_nn = m
        except Exception as e:
            self._errors_at_load["dentaquality_nn"] = str(e)

        # DentaDetect — load RF-DETR once (avoid per-call cold load)
        try:
            if Path(CKPT_DETECT).exists():
                import rfdetr
                self._detect_model = rfdetr.from_checkpoint(str(Path(CKPT_DETECT)))
            else:
                self._errors_at_load["dentadetect"] = f"checkpoint not found: {CKPT_DETECT}"
        except Exception as e:
            self._errors_at_load["dentadetect"] = str(e)

    # ------------------------------------------------------------------ run

    def run(
        self,
        image: np.ndarray,
        patient_age: int = 10,
        patient_id: Optional[str] = None,
        visit_date: Optional[str] = None,
        include_depth: bool = True,
        quality_mode: str = "experimental",   # "strict" | "experimental"
    ) -> PipelineResult:
        """
        Run all 7 modules on a single HWC uint8 RGB image.
        Returns PipelineResult. partial_result=True if any module failed.

        quality_mode:
          "strict"       — reject if rules OR NN rejects/uncertain
          "experimental" — continue with warnings if uncertain; only hard rule-rejection blocks
        """
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"image must be HxWx3 numpy array, got {type(image)} shape={getattr(image,'shape',None)}"
            )
        if image.shape[0] < 16 or image.shape[1] < 16:
            raise ValueError(f"image too small: {image.shape}")

        h, w = image.shape[:2]
        result = PipelineResult(image_width=w, image_height=h)
        result.errors.update(self._errors_at_load)
        if self._errors_at_load:
            result.partial_result = True

        pil_img = Image.fromarray(image.astype(np.uint8))

        # 1. DentaQuality rules
        t0 = time.perf_counter()
        try:
            from dentaquality.assessor import assess_quality
            from dataclasses import asdict
            qr = assess_quality(pil_img)
            result.quality_rules = asdict(qr)
        except Exception as e:
            result.errors["dentaquality_rules"] = str(e)
            result.partial_result = True
        result.processing_time_ms["dentaquality_rules"] = round((time.perf_counter() - t0) * 1000, 1)

        # 2. DentaQuality MobileNetV3 — structured output v2.0
        if self._quality_nn is not None:
            t0 = time.perf_counter()
            try:
                img_q = pil_img.convert("RGB").resize((QUALITY_RES, QUALITY_RES))
                t_q = TF.normalize(
                    TF.to_tensor(img_q),
                    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                )
                with torch.no_grad():
                    logit = self._quality_nn(t_q.unsqueeze(0).to(self.device))
                # Model: BCEWithLogitsLoss, single output logit → sigmoid → P(acceptable)
                acceptance_prob = float(torch.sigmoid(logit).item())
                rejection_prob = 1.0 - acceptance_prob
                if acceptance_prob >= 0.6:
                    predicted_class = "acceptable"
                elif acceptance_prob >= 0.4:
                    predicted_class = "uncertain"
                else:
                    predicted_class = "rejected"
                neural_acceptable = predicted_class == "acceptable"
                rules_acceptable = (result.quality_rules or {}).get("acceptable", True)
                disagreement = neural_acceptable != rules_acceptable
                if disagreement:
                    quality_status = "uncertain"
                elif neural_acceptable:
                    quality_status = "accepted"
                else:
                    quality_status = "rejected"
                result.quality_nn = {
                    "acceptance_probability": round(acceptance_prob, 4),
                    "rejection_probability": round(rejection_prob, 4),
                    "predicted_class": predicted_class,
                    "prediction_confidence": round(max(acceptance_prob, rejection_prob), 4),
                    "rules_acceptable": rules_acceptable,
                    "neural_acceptable": neural_acceptable,
                    "quality_disagreement": disagreement,
                    "quality_status": quality_status,
                    "rejection_reasons": (result.quality_rules or {}).get("issues", []),
                    "schema_version": "2.0",
                }
            except Exception as e:
                result.errors["dentaquality_nn"] = str(e)
                result.partial_result = True
            result.processing_time_ms["dentaquality_nn"] = round(
                (time.perf_counter() - t0) * 1000, 1
            )

        # Combined quality decision
        q_rules_ok = (result.quality_rules or {}).get("acceptable", True)
        q_nn = result.quality_nn or {}
        q_nn_status = q_nn.get("quality_status", "accepted")
        if quality_mode == "strict":
            result.quality_acceptable = q_rules_ok and q_nn_status == "accepted"
        else:
            # experimental: uncertain doesn't block; only hard-rejected blocks
            result.quality_acceptable = q_rules_ok and (q_nn_status != "rejected")

        # 3. DentaToothSeg
        if self._toothseg is not None:
            t0 = time.perf_counter()
            try:
                from pycocotools import mask as mask_api
                img_t = TF.to_tensor(pil_img.convert("RGB")).to(self.device)
                with torch.no_grad():
                    preds = self._toothseg([img_t])[0]
                instances = []
                for i, (box, score, mask) in enumerate(
                        zip(preds["boxes"], preds["scores"], preds["masks"])):
                    if score < TOOTH_SCORE_THRESH:
                        continue
                    binary = (mask[0] >= 0.5).cpu().numpy().astype(np.uint8)
                    encoded = mask_api.encode(np.asfortranarray(binary))
                    encoded["counts"] = encoded["counts"].decode("ascii")
                    instances.append({
                        "instance_id": i + 1,
                        "category": "tooth",
                        "bbox": box.tolist(),   # [x1, y1, x2, y2]
                        "score": round(float(score), 4),
                        "mask": encoded,
                        "fdi": None,
                        "review_status": "pending_professional_review",
                    })
                result.tooth_instances = instances
            except Exception as e:
                result.errors["dentatoothseg"] = str(e)
                result.partial_result = True
            result.processing_time_ms["dentatoothseg"] = round(
                (time.perf_counter() - t0) * 1000, 1
            )

        # 4. DentaDetect — use pre-loaded model
        t0 = time.perf_counter()
        try:
            if self._detect_model is not None:
                with torch.no_grad():
                    detections = self._detect_model.predict(pil_img, threshold=DETECT_THRESHOLD)
                from dentadetect.model import CLASS_NAMES
                instances = []
                if hasattr(detections, "xyxy") and len(detections.xyxy) > 0:
                    for i in range(len(detections.xyxy)):
                        bbox = detections.xyxy[i].tolist()
                        score = float(detections.confidence[i])
                        cls = int(detections.class_id[i])
                        instances.append({
                            "instance_id": i + 1,
                            "bbox": bbox,
                            "score": round(score, 4),
                            "class_id": cls,
                            "class_name": CLASS_NAMES.get(cls, f"class_{cls}"),
                            "label": CLASS_NAMES.get(cls, f"class_{cls}"),
                            "review_status": "pending_professional_review",
                        })
                result.detect_instances = instances
            elif "dentadetect" not in result.errors:
                result.errors["dentadetect"] = "model not loaded"
                result.partial_result = True
        except Exception as e:
            result.errors["dentadetect"] = str(e)
            result.partial_result = True
        result.processing_time_ms["dentadetect"] = round((time.perf_counter() - t0) * 1000, 1)

        # 5. DentaLesionSeg — binary mask + connected component extraction
        lesion_mask_np: Optional[np.ndarray] = None
        unet_candidates: list = []
        if self._lesionseg is not None:
            t0 = time.perf_counter()
            try:
                from pycocotools import mask as mask_api
                img_l = pil_img.convert("RGB").resize((LESION_RES, LESION_RES))
                t_l = TF.normalize(
                    TF.to_tensor(img_l),
                    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                )
                with torch.no_grad():
                    logits = self._lesionseg(t_l.unsqueeze(0).to(self.device))
                prob = torch.sigmoid(logits[0, 0])
                binary = (prob >= 0.5).cpu().numpy().astype(np.uint8)

                if binary.any():
                    encoded = mask_api.encode(np.asfortranarray(binary))
                    encoded["counts"] = encoded["counts"].decode("ascii")
                    result.lesion_mask = encoded

                    # Extract connected components for spatial analysis
                    regions = _extract_lesion_regions(binary, min_area=LESION_MIN_AREA_PX)
                    # Scale bboxes from LESION_RES back to original image coordinates
                    sx = w / LESION_RES
                    sy = h / LESION_RES
                    for idx, reg in enumerate(regions):
                        bx1, by1, bx2, by2 = reg["bbox"]
                        unet_candidates.append({
                            "finding_id": f"unet_{idx+1}",
                            "source": "unet",
                            "lesion_class": None,  # binary model — no class
                            "bbox": [bx1*sx, by1*sy, bx2*sx, by2*sy],
                            "area_px": reg["area"],
                            "review_status": "pending_professional_review",
                        })

                mask_positive_px = int(binary.sum())
                mask_coverage_pct = round(mask_positive_px / max(1, binary.size) * 100, 2)
                # Augment lesion_mask with analysis metadata
                if result.lesion_mask is not None:
                    result.lesion_mask = {
                        **result.lesion_mask,
                        "mask_positive_pixels": mask_positive_px,
                        "mask_coverage_pct": mask_coverage_pct,
                        "lesion_regions_found": len(unet_candidates),
                    }
                else:
                    result.lesion_mask = {
                        "mask_positive_pixels": 0,
                        "mask_coverage_pct": 0.0,
                        "lesion_regions_found": 0,
                    }

            except Exception as e:
                result.errors["dentalesionseg"] = str(e)
                result.partial_result = True
            result.processing_time_ms["dentalesionseg"] = round(
                (time.perf_counter() - t0) * 1000, 1
            )

        # 6. Build merged lesion_findings = RF-DETR detections + U-Net candidates
        # Annotate RF-DETR detections with finding_id for association
        rfdetr_findings = []
        for inst in result.detect_instances:
            rfdetr_findings.append({
                **inst,
                "finding_id": f"det_{inst['instance_id']}",
                "source": "rfdetr",
            })
        result.lesion_findings = rfdetr_findings + unet_candidates

        # 7. Spatial association (all findings → teeth)
        t0 = time.perf_counter()
        try:
            result.spatial_associations = _associate_to_teeth(
                result.lesion_findings,
                result.tooth_instances,
                iou_thresh=SPATIAL_IOU_THRESH,
                contain_thresh=SPATIAL_CONTAIN_THRESH,
                hard_min_iou=SPATIAL_HARD_MIN_IOU,
            )
        except Exception as e:
            result.errors["spatial_association"] = str(e)
            result.partial_result = True
        result.processing_time_ms["spatial_association"] = round(
            (time.perf_counter() - t0) * 1000, 1
        )

        # 8. DentaFDI Kids — spatially-ordered assignment
        t0 = time.perf_counter()
        try:
            eligible = [t for t in result.tooth_instances if t["score"] >= FDI_SCORE_THRESH]
            # Split by arch (y-center vs image midpoint)
            upper = [t for t in eligible if (t["bbox"][1] + t["bbox"][3]) / 2 < h / 2]
            lower = [t for t in eligible if (t["bbox"][1] + t["bbox"][3]) / 2 >= h / 2]

            assignments = (
                _fdi_positions_for_arch(upper, "upper", w, h, patient_age) +
                _fdi_positions_for_arch(lower, "lower", w, h, patient_age)
            )
            assignments = _check_fdi_duplicates(assignments)

            # Propagate FDI back to tooth_instances
            fdi_by_inst = {a["instance_id"]: a["fdi"] for a in assignments}
            for inst in result.tooth_instances:
                inst["fdi"] = fdi_by_inst.get(inst["instance_id"])

            result.fdi_assignments = assignments
        except Exception as e:
            result.errors["dentafdi"] = str(e)
            result.partial_result = True
        result.processing_time_ms["dentafdi"] = round((time.perf_counter() - t0) * 1000, 1)

        # 9. DentaDepth (optional — also gated by enable_depth flag)
        if include_depth and self._enable_depth:
            t0 = time.perf_counter()
            try:
                from dentadepth.estimator import estimate_depth
                depth_r = estimate_depth(
                    image, device=self.device, weights_path=WEIGHTS_DEPTH
                )
                result.depth = {
                    "note": depth_r.get("note", "depth_relative_experimental_not_clinical"),
                    "shape": [
                        len(depth_r.get("depth_map", [])),
                        len((depth_r.get("depth_map") or [[]])[0]),
                    ],
                    "inference_seconds": depth_r.get("inference_seconds"),
                }
            except Exception as e:
                result.errors["dentadepth"] = str(e)
                result.partial_result = True
            result.processing_time_ms["dentadepth"] = round(
                (time.perf_counter() - t0) * 1000, 1
            )

        # 10. DentaGrowth (only if patient context provided)
        if patient_id and visit_date:
            t0 = time.perf_counter()
            try:
                from dentagrowth.tracker import PatientTimeline, update_timeline, summarize_timeline
                # Only pass teeth with assigned FDI
                detections_for_growth = [
                    {"fdi": a["fdi"], "event_type": "present", "score": a.get("confidence", 0.0)}
                    for a in result.fdi_assignments
                    if a.get("fdi") and "ambiguous" not in a.get("review_status", "")
                ]
                tl = PatientTimeline(patient_id=patient_id)
                tl = update_timeline(tl, visit_date, detections_for_growth, run_id="pipeline")
                growth = summarize_timeline(tl)
                # Confirm no auto-promotion: all findings remain pending_professional_review
                growth["confirmed_findings"] = []
                result.growth_summary = growth
            except Exception as e:
                result.errors["dentagrowth"] = str(e)
                result.partial_result = True
            result.processing_time_ms["dentagrowth"] = round(
                (time.perf_counter() - t0) * 1000, 1
            )

        return result

    def model_versions(self) -> Dict[str, Any]:
        """Return per-module version info without absolute paths."""
        return {
            "dentatoothseg": {"enabled": self._toothseg is not None, "checkpoint": Path(CKPT_TOOTHSEG).name},
            "dentalesionseg": {"enabled": self._lesionseg is not None, "checkpoint": Path(CKPT_LESIONSEG).name if self._enable_lesionseg else None},
            "dentaquality_nn": {"enabled": self._quality_nn is not None, "checkpoint": Path(CKPT_QUALITY).name},
            "dentadetect": {"enabled": self._detect_model is not None, "checkpoint": Path(CKPT_DETECT).name},
            "dentadepth": {"enabled": self._enable_depth, "checkpoint": "model.safetensors"},
            "dentafdi": {"enabled": True, "checkpoint": None},
            "dentagrowth": {"enabled": True, "checkpoint": None},
        }


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

_default_pipeline: Optional[DentaiaPipeline] = None


def run_pipeline(
    image: np.ndarray,
    patient_age: int = 10,
    patient_id: Optional[str] = None,
    visit_date: Optional[str] = None,
    include_depth: bool = True,
    quality_mode: str = "experimental",
) -> PipelineResult:
    """Run the shared singleton pipeline. Loads models on first call."""
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = DentaiaPipeline()
    return _default_pipeline.run(
        image, patient_age=patient_age,
        patient_id=patient_id, visit_date=visit_date,
        include_depth=include_depth, quality_mode=quality_mode,
    )
