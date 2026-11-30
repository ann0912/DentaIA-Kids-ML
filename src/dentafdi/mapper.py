"""DentaFDI Kids — rule-based FDI notation for mixed dentition (ages 6–12).

The FDI Two-Digit Notation is used:
  - Deciduous (primary):  11-series → 51-55, 61-65, 71-75, 81-85
  - Permanent (adult):    11-series → 11-18, 21-28, 31-38, 41-48

This module assigns candidate FDI codes from segmentation masks based on
anatomical position (arch position + quadrant estimate from image geometry).
It does NOT perform clinical diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# FDI deciduous codes per quadrant (Q5-Q8)
DECIDUOUS_FDI: Dict[int, List[str]] = {
    5: ["51", "52", "53", "54", "55"],   # upper-right
    6: ["61", "62", "63", "64", "65"],   # upper-left
    7: ["71", "72", "73", "74", "75"],   # lower-left
    8: ["81", "82", "83", "84", "85"],   # lower-right
}

# FDI permanent codes per quadrant (Q1-Q4), incisors to 2nd molar only (pedo scope)
PERMANENT_FDI: Dict[int, List[str]] = {
    1: ["11", "12", "13", "14", "15", "16", "17"],   # upper-right
    2: ["21", "22", "23", "24", "25", "26", "27"],   # upper-left
    3: ["31", "32", "33", "34", "35", "36", "37"],   # lower-left
    4: ["41", "42", "43", "44", "45", "46", "47"],   # lower-right
}

# FDI tooth type labels
TOOTH_TYPE: Dict[str, str] = {
    "1": "central_incisor",
    "2": "lateral_incisor",
    "3": "canine",
    "4": "first_premolar_or_deciduous_molar",
    "5": "second_premolar_or_deciduous_molar",
    "6": "first_molar",
    "7": "second_molar",
    "8": "third_molar",
}


@dataclass
class FDIResult:
    instance_id: int
    fdi_candidates: List[str]       # ordered by confidence (most likely first)
    dentition: str                  # "deciduous" | "permanent" | "mixed" | "unknown"
    tooth_type: Optional[str]
    quadrant: Optional[int]         # 1-8 (FDI quadrant)
    confidence: float               # 0.0–1.0 rule confidence (not clinical probability)
    schema_version: str = "1.0"
    review_status: str = "pending_professional_review"


def _estimate_quadrant(
    cx: float,
    cy: float,
    image_width: int,
    image_height: int,
    arch: str = "unknown",
) -> Optional[int]:
    """Estimate FDI quadrant from normalised centroid position.

    Conventions (frontal intraoral photo):
      - x < 0.5 → patient's left side (viewer's right)
      - y < 0.5 → upper arch (if vertical placement is reliable)
    """
    if image_width == 0 or image_height == 0:
        return None
    nx = cx / image_width
    ny = cy / image_height

    # Determine upper/lower from y-position heuristic
    if arch == "upper":
        is_upper = True
    elif arch == "lower":
        is_upper = False
    else:
        is_upper = ny < 0.5

    # Determine left/right: in frontal view patient's right is on viewer's left
    is_patient_right = nx < 0.5

    if is_upper and is_patient_right:
        return 1   # upper-right → permanent Q1 / deciduous Q5
    elif is_upper and not is_patient_right:
        return 2   # upper-left  → permanent Q2 / deciduous Q6
    elif not is_upper and not is_patient_right:
        return 3   # lower-left  → permanent Q3 / deciduous Q7
    else:
        return 4   # lower-right → permanent Q4 / deciduous Q8


def _arch_position_to_index(
    arch_position: int,
    total_in_arch: int,
) -> int:
    """Map 0-based position in arch to 1-based FDI tooth number index (1–8)."""
    if total_in_arch <= 0:
        return 1
    half = total_in_arch / 2.0
    # Position relative to midline (0 = central incisor)
    pos = int(round(abs(arch_position - (half - 0.5)))) + 1
    return max(1, min(pos, 8))


def assign_fdi(
    instance_id: int,
    bbox: List[float],              # [x, y, w, h] in pixels
    image_width: int,
    image_height: int,
    arch_position: Optional[int] = None,
    total_in_arch: Optional[int] = None,
    arch: str = "unknown",          # "upper" | "lower" | "unknown"
    patient_age: Optional[int] = None,
) -> FDIResult:
    """Assign FDI candidate codes to a segmented tooth instance.

    Rules:
    1. Estimate quadrant from bbox centroid.
    2. Estimate tooth number from arch position (if provided).
    3. Determine dentition type from patient age:
       - age < 6  → likely deciduous
       - 6 ≤ age ≤ 12 → mixed (both candidates)
       - age > 12 → likely permanent
    4. Confidence decreases when arch_position is unknown.
    """
    cx = bbox[0] + bbox[2] / 2.0
    cy = bbox[1] + bbox[3] / 2.0
    quadrant = _estimate_quadrant(cx, cy, image_width, image_height, arch)

    tooth_index = 1
    if arch_position is not None and total_in_arch is not None:
        tooth_index = _arch_position_to_index(arch_position, total_in_arch)
    has_arch_info = arch_position is not None

    # Determine dentition from age
    if patient_age is None:
        dentition = "unknown"
    elif patient_age < 6:
        dentition = "deciduous"
    elif patient_age <= 12:
        dentition = "mixed"
    else:
        dentition = "permanent"

    candidates: List[str] = []
    if quadrant is not None:
        # Build candidates based on dentition priority
        dec_q = quadrant + 4           # deciduous quadrant (5-8)
        perm_q = quadrant              # permanent quadrant (1-4)

        def _fdi_code(table, q, idx):
            teeth = table.get(q, [])
            i = min(idx - 1, len(teeth) - 1)
            return teeth[i] if teeth else None

        if dentition in ("deciduous", "mixed"):
            dec = _fdi_code(DECIDUOUS_FDI, dec_q, tooth_index)
            if dec:
                candidates.append(dec)
        if dentition in ("permanent", "mixed", "unknown"):
            perm = _fdi_code(PERMANENT_FDI, perm_q, tooth_index)
            if perm:
                candidates.append(perm)
        if dentition == "unknown" and not candidates:
            # Add all in quadrant as a fallback
            for q in (dec_q, perm_q):
                for table in (DECIDUOUS_FDI, PERMANENT_FDI):
                    code = _fdi_code(table, q, tooth_index)
                    if code and code not in candidates:
                        candidates.append(code)

    tooth_type = TOOTH_TYPE.get(str(tooth_index))
    confidence = 0.6 if has_arch_info else 0.3
    if quadrant is None:
        confidence *= 0.5

    return FDIResult(
        instance_id=instance_id,
        fdi_candidates=candidates,
        dentition=dentition,
        tooth_type=tooth_type,
        quadrant=quadrant,
        confidence=round(confidence, 3),
    )
