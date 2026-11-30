"""Evaluator helper for DentaToothSeg — called by evaluate_all.py."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

RUNS_DIR = Path(os.getenv("DENTAIA_RUNS_DIR", "D:/DentaIA-runs"))
LOCAL_RUNS = Path("runs")

results = []
for d in [RUNS_DIR, LOCAL_RUNS]:
    if d.exists():
        for p in d.glob("*/results.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                results.append(data)
            except Exception:
                pass

best = max(
    results,
    key=lambda r: ((r.get("validation") or {}).get("mask_ap50") or 0),
    default=None,
)
if not best:
    print(json.dumps({"error": "no results.json found", "searched": [str(RUNS_DIR), str(LOCAL_RUNS)]}))
    sys.exit(0)

run_id = best["run_id"]
ckpts = sorted(
    list(RUNS_DIR.glob(run_id + "/*.pt")) + list(LOCAL_RUNS.glob(run_id + "/*.pt")),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
ckpt = ckpts[0] if ckpts else None

sha = "unavailable"
inference_ok = False
if ckpt and ckpt.exists():
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:8]
    from dentatoothseg.model import build_model
    cfg = {"resolution": 800, "detections_per_image": 10, "initialization": "imagenet"}
    m = build_model(cfg).eval()
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    m.load_state_dict(state["model"])
    with torch.no_grad():
        out = m([torch.rand(3, 64, 64)])
    assert "boxes" in out[0]
    inference_ok = True

v = best.get("validation") or {}
print(json.dumps({
    "run_id": run_id,
    "checkpoint": str(ckpt),
    "sha256_8": sha,
    "val_map": v.get("mask_ap"),
    "val_map50": v.get("mask_ap50"),
    "early_stop_best": best.get("early_stop_best"),
    "real_inference_ok": inference_ok,
}))
