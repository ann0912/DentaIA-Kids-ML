"""Evaluator helper for DentaQuality MobileNetV3 — called by evaluate_all.py."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

RUNS_DIR = Path(os.getenv("DENTAIA_RUNS_DIR", "D:/DentaIA-runs"))

# prefer epoch-0025 (best val F1=0.9779), fallback to latest
ckpts = sorted(RUNS_DIR.glob("quality-*/epoch-*.pt"), key=lambda p: p.stat().st_mtime)
ckpt = next((p for p in ckpts if "0025" in p.name), ckpts[-1] if ckpts else None)

if not ckpt:
    print(json.dumps({"error": "no quality checkpoint", "searched": str(RUNS_DIR)}))
    sys.exit(0)

sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:8]

from dentaquality.train_pipeline import build_mobilenet

m = build_mobilenet(pretrained=False).eval()
state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
m.load_state_dict(state["model"])

preds = []
for v in [5, 128, 250]:
    img = np.full((224, 224, 3), v, dtype=np.uint8)
    t = TF.normalize(TF.to_tensor(img), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    with torch.no_grad():
        logit = m(t.unsqueeze(0))
        prob = torch.sigmoid(logit).item()
    preds.append({"value": v, "prob": round(prob, 4), "acceptable": prob >= 0.5})

print(json.dumps({
    "checkpoint": str(ckpt),
    "sha256_8": sha,
    "predictions": preds,
    "real_inference_ok": True,
}))
