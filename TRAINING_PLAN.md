# DentaIA Kids ML — Training Plan

**Updated:** 2026-11-29

---

## Phase gates

| Gate | Condition | Status |
|---|---|---|
| G0 | Synthetic smoke passes (45 tests, verify_all, orchestrator) | ✅ DONE |
| G1 | IOP-Compass authorized + converted | BLOCKED A1 |
| G2 | DentaToothSeg trained on IOP-Compass | Requires G1 |
| G3 | rfdetr installed + RF-DETR Small loaded | BLOCKED A3 |
| G4 | DentaDetect evaluated on dental images | Requires G3 |
| G5 | transformers + Depth Anything V2 Small loaded | BLOCKED A2+A5 |
| G6 | DentaDepth inference on intraoral images | Requires G5 |
| G7 | Lesion annotation (~200 images) complete | BLOCKED A6 |
| G8 | DentaLesionSeg trained | Requires G7 |

---

## Training queue (sequential, one GPU at a time)

### Queue entry: DentaToothSeg — IOP-Compass (Gate G2)

**Requires:** G1 (IOP-Compass authorized, converted, split)

**Setup steps (after authorization):**
```bash
# 1. Convert IOP-Compass ZIP to COCO format
.venv\Scripts\python.exe -B scripts/convert_iop.py \
    --zip D:\USER\Downloads\IOP-Compass-v4_Samples.zip \
    --out data/iop_compass

# 2. Split 80/10/10 by patient
.venv\Scripts\python.exe -B scripts/split_dataset.py \
    --src data/iop_compass --out data/splits

# 3. Create production experiment config
# configs/iop_v1.toml — example values:
#   run_id = "iop-v1"
#   dataset = "data/splits/train"
#   resolution = 512
#   batch_size = 2
#   max_steps = 500
#   checkpoint_every = 100
#   amp = true
#   device = "cuda"
#   early_stop_patience = 50
#   early_stop_metric = "mask_ap"
```

**Run:**
```bash
.venv\Scripts\python.exe -B scripts/train_all.py --module dentatoothseg
```

**VRAM budget:** ~717 MiB baseline (batch=1, res=512). Estimated ~1.5 GiB at batch=2.

---

### Queue entry: DentaDetect — RF-DETR Small eval (Gate G4)

**Requires:** G3 (rfdetr installed)

```bash
# After authorization:
.venv\Scripts\python.exe -m pip install rfdetr

# Evaluate on IOP-Compass images (after G1):
.venv\Scripts\python.exe -B scripts/evaluate_all.py --module dentadetect
```

RF-DETR Small checkpoint auto-downloads on first `RFDETRSmall()` call (~150 MB from Roboflow Hub).

---

### Queue entry: DentaDepth — Depth Anything V2 inference (Gate G6)

**Requires:** G5 (transformers + accelerate installed, weights downloaded)

```bash
# After authorization:
.venv\Scripts\python.exe -m pip install transformers accelerate

# Weights download (one-time, ~99 MB):
.venv\Scripts\python.exe -c "
from transformers import AutoModelForDepthEstimation, AutoImageProcessor
AutoModelForDepthEstimation.from_pretrained(
    'depth-anything/Depth-Anything-V2-Small-hf'
).save_pretrained('weights/depth_anything_v2_small')
AutoImageProcessor.from_pretrained(
    'depth-anything/Depth-Anything-V2-Small-hf'
).save_pretrained('weights/depth_anything_v2_small')
"

# Update dentadepth estimator weights_path in config, then:
.venv\Scripts\python.exe -B scripts/verify_all.py
```

---

### Queue entry: DentaLesionSeg — U-Net training (Gate G8)

**Requires:** G7 (~200 annotated lesion mask images)

**Annotation approach:**
1. Authorize IOP-Compass images (overlaps with G1)
2. Use CVAT (open source, self-hosted) or Label Studio for polygon annotation
3. Export as COCO instance segmentation format
4. Create `configs/lesion_v1.toml` with binary segmentation settings

**Architecture ready:** `src/dentalesionseg/model.py` — `UNetResNet34` (torchvision ResNet-34 encoder + custom decoder). No new installs needed.

---

## Early stopping config (to add to production experiment TOMLs)

```toml
# Add to any training config when real data is available:
early_stop_patience    = 30    # steps without improvement
early_stop_metric      = "mask_ap"   # or "dice" for lesion seg
early_stop_min_delta   = 0.001
```

**Note:** `pipeline.py` currently does not parse `early_stop_*` keys — these will need to be wired in when real training begins. The synthetic smoke runs do not require early stopping.

---

## VRAM-aware batch size guidance (RTX 3060 12 GiB)

| Model | res | batch | est. VRAM |
|---|---|---|---|
| DentaToothSeg Mask R-CNN | 512 | 1 | ~1 GiB |
| DentaToothSeg Mask R-CNN | 512 | 2 | ~1.5 GiB |
| DentaToothSeg Mask R-CNN | 800 | 1 | ~2.5 GiB |
| DentaLesionSeg U-Net | 512 | 4 | ~1 GiB |
| DentaLesionSeg U-Net | 512 | 8 | ~2 GiB |
| DentaDepth (inference only) | 480 | 1 | ~0.5 GiB |

AMP (`amp = true`) halves memory for forward/backward at the cost of an `init_scale=128` GradScaler.

---

## Resources summary

| Resource | URL | License | Size | Status |
|---|---|---|---|---|
| IOP-Compass v4 | https://ditto.ing.unimore.it/iop-compass/ | CC BY-NC-SA 4.0 | ~200 MB | Account required |
| Depth Anything V2 Small | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf | Apache 2.0 | ~99 MB | No gate |
| rfdetr v1.12.1 | https://pypi.org/project/rfdetr/ | Apache 2.0 | ~50 MB | pip install |
| RF-DETR Small checkpoint | Auto via RFDETRSmall() / Roboflow/rf-detr-small | Apache 2.0 | ~150 MB | Auto on first use |
| transformers>=4.40 | PyPI | Apache 2.0 | ~400 MB | pip install |
| accelerate | PyPI | Apache 2.0 | ~100 MB | pip install |
| Children's Dental Panoramic (reference) | https://doi.org/10.1038/s41597-023-02237-5 | CC BY 4.0 | — | Pediatric reference only |

**No commercial datasets. No real patient data. All training data must be synthetic or from authorized academic sources.**
