"""Pydantic request/response schemas for DentaIA API v1."""
from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    age: Optional[int] = Field(None, ge=0, le=120, description="Patient age in years")
    image_id: Optional[str] = None
    visit_id: Optional[str] = None
    request_id: Optional[str] = None
    intraoral_view: Optional[str] = Field(
        None,
        description="full_arch | anterior | posterior_right | posterior_left | unknown",
    )
    orientation: Optional[str] = Field(None, description="upper | lower | unknown")
    analysis_mode: str = Field("deployment", description="deployment | experimental")
    include_depth: bool = Field(True, description="Run DentaDepth (optional, experimental)")


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

class QualityResponse(BaseModel):
    rules_acceptable: bool
    neural_acceptable: Optional[bool] = None
    quality_status: str  # accepted | rejected | uncertain
    quality_disagreement: bool = False
    acceptance_probability: Optional[float] = None
    rejection_probability: Optional[float] = None
    prediction_confidence: Optional[float] = None
    rejection_reasons: List[str] = Field(default_factory=list)
    schema_version: str = "2.0"


class FDICandidate(BaseModel):
    fdi: Optional[str]
    dentition: Optional[str]
    tooth_type: Optional[str]
    quadrant: Optional[str]
    confidence: float
    review_status: str


class DentalInstance(BaseModel):
    instance_id: int
    category: str = "tooth"
    bbox: List[float]        # [x1, y1, x2, y2] in original image pixels
    score: float
    fdi: Optional[str] = None
    fdi_candidates: List[str] = Field(default_factory=list)
    arch: Optional[str] = None
    arch_position: Optional[int] = None
    review_status: str = "pending_professional_review"
    # mask omitted from API response (too large); use mask_thumbnail if needed
    mask_thumbnail_b64: Optional[str] = None  # base64 PNG ≤256px, or null


class Detection(BaseModel):
    instance_id: int
    bbox: List[float]
    score: float
    class_id: int
    class_name: str
    review_status: str = "pending_professional_review"


class LesionFinding(BaseModel):
    finding_id: str
    source: str                  # rfdetr | unet
    lesion_class: Optional[str]  # None for unet binary
    bbox: Optional[List[float]]
    score: Optional[float] = None
    area_px: Optional[int] = None
    review_status: str = "pending_professional_review"


class SpatialAssociation(BaseModel):
    finding_id: str
    label: Optional[str]
    source: str
    tooth_instance_id: Optional[int]
    tooth_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    iou: Optional[float]
    containment: Optional[float]
    association_type: str  # assigned | ambiguous | unassigned | soft_tissue_finding | not_applicable


class FDISummary(BaseModel):
    total_assigned: int
    total_ambiguous: int
    total_null: int
    dentition_detected: Optional[str]
    all_pending_review: bool = True


class ModelVersionInfo(BaseModel):
    module: str
    enabled: bool
    run_id: Optional[str]
    sha256_prefix: Optional[str]
    checkpoint_name: Optional[str]


# ---------------------------------------------------------------------------
# Top-level response
# ---------------------------------------------------------------------------

_STANDARD_LIMITATIONS = [
    "No clinical or pediatric validation performed.",
    "Results require professional review before any clinical use.",
    "Models trained on adult dentition (IOP-Compass). Pediatric generalization not validated.",
    "DentaDepth outputs relative depth only — not metric 3D reconstruction.",
]


class AnalyzeResponse(BaseModel):
    schema_version: str = "1.0"
    run_id: str
    image_id: Optional[str]
    analysis_status: str  # complete | partial | quality_rejected | error
    processing_time_ms: Dict[str, float]
    quality: QualityResponse
    dental_instances: List[DentalInstance]
    detections: List[Detection]
    lesion_findings: List[LesionFinding]
    spatial_associations: List[SpatialAssociation]
    fdi_summary: FDISummary
    depth_available: bool
    partial_result: bool
    errors: Dict[str, str]
    model_versions: List[ModelVersionInfo]
    analysis_limitations: List[str] = Field(default_factory=lambda: list(_STANDARD_LIMITATIONS))
    professional_review_required: bool = True


# ---------------------------------------------------------------------------
# Converter: PipelineResult → AnalyzeResponse
# ---------------------------------------------------------------------------

def _mask_thumbnail(coco_mask: Optional[dict]) -> Optional[str]:
    """Encode a small version of a COCO RLE mask as base64 PNG, or return None."""
    if coco_mask is None:
        return None
    try:
        from pycocotools import mask as mask_api
        binary = mask_api.decode(coco_mask).astype(np.uint8) * 255
        from PIL import Image as PILImage
        pil = PILImage.fromarray(binary, mode="L")
        pil.thumbnail((256, 256))
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def pipeline_result_to_response(
    result,
    run_id: str,
    image_id: Optional[str],
    model_versions: List[ModelVersionInfo],
) -> AnalyzeResponse:
    """Map PipelineResult dataclass → AnalyzeResponse Pydantic model."""

    # Quality
    q_rules = result.quality_rules or {}
    q_nn = result.quality_nn or {}
    quality = QualityResponse(
        rules_acceptable=q_rules.get("acceptable", True),
        neural_acceptable=q_nn.get("neural_acceptable"),
        quality_status=q_nn.get("quality_status", "accepted" if q_rules.get("acceptable", True) else "rejected"),
        quality_disagreement=q_nn.get("quality_disagreement", False),
        acceptance_probability=q_nn.get("acceptance_probability"),
        rejection_probability=q_nn.get("rejection_probability"),
        prediction_confidence=q_nn.get("prediction_confidence"),
        rejection_reasons=q_nn.get("rejection_reasons") or q_rules.get("issues", []),
    )

    # Dental instances — strip COCO mask, attach thumbnail
    dental_instances = []
    for inst in result.tooth_instances:
        fdi_cands = []
        for a in result.fdi_assignments:
            if a.get("instance_id") == inst.get("instance_id"):
                fdi_cands = [c for c in (a.get("fdi_candidates") or []) if c]
                break
        dental_instances.append(DentalInstance(
            instance_id=inst["instance_id"],
            bbox=inst["bbox"],
            score=inst["score"],
            fdi=inst.get("fdi"),
            fdi_candidates=fdi_cands,
            arch=next((a.get("arch") for a in result.fdi_assignments
                       if a.get("instance_id") == inst["instance_id"]), None),
            arch_position=next((a.get("arch_position") for a in result.fdi_assignments
                                if a.get("instance_id") == inst["instance_id"]), None),
            review_status=inst.get("review_status", "pending_professional_review"),
            mask_thumbnail_b64=_mask_thumbnail(inst.get("mask")),
        ))

    # Detections
    detections = [
        Detection(
            instance_id=d["instance_id"],
            bbox=d["bbox"],
            score=d["score"],
            class_id=d["class_id"],
            class_name=d["class_name"],
            review_status=d.get("review_status", "pending_professional_review"),
        )
        for d in result.detect_instances
    ]

    # Lesion findings
    lesion_findings = [
        LesionFinding(
            finding_id=f["finding_id"],
            source=f.get("source", "unknown"),
            lesion_class=f.get("class_name") or f.get("lesion_class"),
            bbox=f.get("bbox"),
            score=f.get("score"),
            area_px=f.get("area_px"),
            review_status=f.get("review_status", "pending_professional_review"),
        )
        for f in result.lesion_findings
    ]

    # Spatial associations
    spatial = [
        SpatialAssociation(
            finding_id=str(a["finding_id"]),
            label=a.get("label"),
            source=a.get("source", ""),
            tooth_instance_id=a.get("tooth_instance_id"),
            tooth_candidates=a.get("tooth_candidates", []),
            iou=a.get("iou"),
            containment=a.get("containment"),
            association_type=a.get("association_type", "unassigned"),
        )
        for a in result.spatial_associations
    ]

    # FDI summary
    total_assigned = sum(1 for a in result.fdi_assignments if a.get("fdi") and "ambiguous" not in a.get("review_status", ""))
    total_ambiguous = sum(1 for a in result.fdi_assignments if "ambiguous" in a.get("review_status", ""))
    total_null = sum(1 for a in result.fdi_assignments if not a.get("fdi"))
    dentitions = [a.get("dentition") for a in result.fdi_assignments if a.get("dentition")]
    dentition_detected = max(set(dentitions), key=dentitions.count) if dentitions else None

    fdi_summary = FDISummary(
        total_assigned=total_assigned,
        total_ambiguous=total_ambiguous,
        total_null=total_null,
        dentition_detected=dentition_detected,
    )

    # Analysis status
    if result.errors and not result.partial_result:
        status = "error"
    elif result.partial_result:
        status = "partial"
    elif not result.quality_acceptable:
        status = "quality_rejected"
    else:
        status = "complete"

    return AnalyzeResponse(
        run_id=run_id,
        image_id=image_id,
        analysis_status=status,
        processing_time_ms=result.processing_time_ms,
        quality=quality,
        dental_instances=dental_instances,
        detections=detections,
        lesion_findings=lesion_findings,
        spatial_associations=spatial,
        fdi_summary=fdi_summary,
        depth_available=result.depth is not None,
        partial_result=result.partial_result,
        errors=result.errors,
        model_versions=model_versions,
    )
