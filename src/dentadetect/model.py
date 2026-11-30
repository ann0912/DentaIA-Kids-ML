"""DentaDetect — RF-DETR Small dental object detection.

Loads the DentaIA Premium checkpoint trained on 6 dental pathology classes.
Clinical validation: false. Academic non-commercial use only.
"""
from __future__ import annotations

from pathlib import Path

DEFAULT_CHECKPOINT = Path("runs/dentadetect/pretrained/checkpoint_best_ema.pth")

CLASS_NAMES = {
    0: "calculus",
    1: "caries",
    2: "gingivitis",
    3: "missing teeth",
    4: "tooth_discolation",
    5: "ulcer",
}

OPERATIONAL_THRESHOLD = 0.35
RESOLUTION = 512
NUM_CLASSES = 6


def build_model(checkpoint_path: str | Path | None = None):
    """Load RF-DETR Small from the DentaIA dental checkpoint.

    Returns rfdetr.detr.RFDETR ready for .predict() calls.
    """
    import rfdetr

    path = Path(checkpoint_path or DEFAULT_CHECKPOINT)
    if not path.exists():
        raise FileNotFoundError(
            f"DentaDetect checkpoint not found at {path}. "
            "Copy checkpoint_best_ema.pth to runs/dentadetect/pretrained/"
        )
    return rfdetr.from_checkpoint(str(path))
