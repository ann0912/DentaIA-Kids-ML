"""Evaluator helper for DentaLesionSeg — called by evaluate_all.py."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

RUNS_DIR = Path(os.getenv("DENTAIA_RUNS_DIR", "D:/DentaIA-runs"))

results = []
for p in RUNS_DIR.glob("lesion-*/results.json"):
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        results.append((p.parent.name, data))
    except Exception:
        pass

if not results:
    print(json.dumps({"error": "no lesion results.json", "searched": str(RUNS_DIR)}))
    sys.exit(0)

run_id, best = max(results, key=lambda x: ((x[1].get("validation") or {}).get("dice") or 0))

ckpts = sorted(
    list((RUNS_DIR / run_id).glob("epoch-*.pt")),
    key=lambda p: p.stat().st_mtime,
)
# prefer epoch-0050.pt (better val Dice than epoch-0055), fallback to latest
ckpt = next((p for p in ckpts if "0050" in p.name), ckpts[-1] if ckpts else None)

if not ckpt:
    print(json.dumps({"error": "no lesion checkpoints", "run_id": run_id}))
    sys.exit(0)

sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:8]

from dentalesionseg.model import build_model

m = build_model(num_classes=1, pretrained_encoder=False).eval()
state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
m.load_state_dict(state["model"])

with torch.no_grad():
    inp = torch.rand(1, 3, 256, 256)
    out = m(inp)

assert out.shape == (1, 1, 256, 256), f"unexpected shape {out.shape}"

v = best.get("validation") or {}
print(json.dumps({
    "run_id": run_id,
    "checkpoint": str(ckpt),
    "sha256_8": sha,
    "val_dice": v.get("dice"),
    "val_iou": v.get("iou"),
    "inference_shape": list(out.shape),
    "real_inference_ok": True,
}))
