"""Singleton model loader — all checkpoints loaded once at server startup."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

# ── Checkpoint paths (override via env vars for cloud deployment) ──────────
CKPT_TOOTHSEG  = os.getenv("CKPT_TOOTHSEG",  "D:/DentaIA-runs/iop-v2-imagenet/step-006200.pt")
CKPT_LESIONSEG = os.getenv("CKPT_LESIONSEG", "D:/DentaIA-runs/lesion-v1-imagenet/epoch-0055.pt")
CKPT_QUALITY   = os.getenv("CKPT_QUALITY",   "D:/DentaIA-runs/quality-v1-imagenet/epoch-0030.pt")
CKPT_DETECT    = os.getenv("CKPT_DETECT",    "runs/dentadetect/pretrained/checkpoint_best_ema.pth")
WEIGHTS_DEPTH  = os.getenv("WEIGHTS_DEPTH",  "weights/depth_anything_v2_small")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ModelStore:
    """Holds all loaded models. Instantiated once at startup."""

    def __init__(self):
        self.device = DEVICE
        self.toothseg  = None
        self.lesionseg = None
        self.quality   = None   # MobileNetV3
        self.detect    = None   # RF-DETR (loaded lazily by rfdetr lib)
        self.depth_path = WEIGHTS_DEPTH

    def load_all(self):
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

        self._load_toothseg()
        self._load_lesionseg()
        self._load_quality()
        # DentaDetect loads itself via rfdetr on first call — no preload needed
        # DentaDepth loads transformers model on first call
        print(f"[loader] all models ready on {self.device}")

    # ── DentaToothSeg ──────────────────────────────────────────────────────
    def _load_toothseg(self):
        from dentatoothseg.model import build_model
        cfg = {"detections_per_image": 100}
        model = build_model(cfg)
        ckpt = torch.load(CKPT_TOOTHSEG, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        model.eval().to(self.device)
        self.toothseg = model
        print(f"[loader] toothseg loaded from {CKPT_TOOTHSEG}")

    # ── DentaLesionSeg ─────────────────────────────────────────────────────
    def _load_lesionseg(self):
        from dentalesionseg.model import build_model
        model = build_model(num_classes=1, pretrained_encoder=False)
        ckpt = torch.load(CKPT_LESIONSEG, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        model.eval().to(self.device)
        self.lesionseg = model
        print(f"[loader] lesionseg loaded from {CKPT_LESIONSEG}")

    # ── DentaQuality MobileNetV3 ───────────────────────────────────────────
    def _load_quality(self):
        from dentaquality.train_pipeline import build_mobilenet
        model = build_mobilenet(pretrained=False)
        ckpt = torch.load(CKPT_QUALITY, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        model.eval().to(self.device)
        self.quality = model
        print(f"[loader] quality loaded from {CKPT_QUALITY}")


# Global singleton — created on import, populated by load_all()
store = ModelStore()
