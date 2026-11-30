# DentaIA Kids ML — Consolidated Authorization Requests

**Single document for all pending downloads and installations.**
Do not proceed with any item without explicit approval.

---

## Summary

| # | Resource | Modules | Action | License | Size | Status |
|---|---|---|---|---|---|---|
| A1 | IOP-Compass v3 dataset | DentaToothSeg | Extract + convert | CC BY-NC-SA 4.0 (academic) | ~200 MB | **DONE** ✓ (samples in D:\USER\Downloads, converted) |
| A2 | Depth Anything V2 Small weights | DentaDepth | HuggingFace download | Apache 2.0 | 94.6 MB | **DONE** ✓ |
| A3 | rfdetr + RF-DETR dental checkpoint | DentaDetect | pip install + copy | Apache 2.0 | ~250 MB | **DONE** ✓ |
| A5 | transformers-5.24.1 + accelerate-1.16.0 | DentaDepth | pip install | Apache 2.0 | ~500 MB | **DONE** ✓ |
| A6 | DentaLesionSeg lesion mask dataset | DentaLesionSeg | Annotate or acquire | TBD | TBD | LOW |
| A7 | DentaQuality labeled image set | DentaQuality | Annotate internally | N/A | TBD | LOW |

---

## A1 — IOP-Compass v4 Dental Dataset

| Field | Value |
|---|---|
| **Resource** | IOP-Compass-v4_Samples.zip |
| **Local path** | D:\USER\Downloads\IOP-Compass-v4_Samples.zip (already downloaded) |
| **Dataset** | 25 PNG + 25 JSON, 5 patients, 422 tooth instances, resolutions up to 6048×4032 |
| **Format** | patient_id, case_name, FDI notation (permanent), contours per tooth |
| **License** | CC BY-NC-SA 4.0 (preliminary — exact conditions PENDING confirmation) |
| **Purpose** | Train DentaToothSeg Mask R-CNN on real intraoral dental segmentation |
| **Modules** | DentaToothSeg (primary) |
| **Dataset page** | https://ditto.ing.unimore.it/iop-compass/ |
| **GitHub** | https://github.com/AImageLab-zip/IOP-Compass |
| **Paper** | MICCAI 2024 — AImageLab (Univ. Modena) |
| **Action needed** | 1) Register an account at ditto.ing.unimore.it  2) Accept CC BY-NC-SA 4.0 terms  3) Cite MICCAI 2024 paper in any publication |
| **Blocker detail** | Account registration gate confirmed. Anonymous download not available. No other monetary or institutional gating. |
| **Note** | FDI observed is permanent only — does not represent pediatric population. Use as pipeline verification, not generalization claim. |

**When authorized:**
```bash
.venv\Scripts\python.exe -B scripts/convert_iop.py --zip D:\USER\Downloads\IOP-Compass-v4_Samples.zip
.venv\Scripts\python.exe -B scripts/split_dataset.py
.venv\Scripts\python.exe -B scripts/train_all.py --module dentatoothseg
```

---

## A2 — Depth Anything V2 Small (HuggingFace)

| Field | Value |
|---|---|
| **Resource** | depth-anything/Depth-Anything-V2-Small-hf |
| **URL** | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf |
| **License** | Apache 2.0 ✓ |
| **Architecture** | DPT + DINOv2 backbone, 24.8M params, F32 Safetensors |
| **Approx. size** | ~99 MB (model.safetensors confirmed) |
| **No download restrictions** | Confirmed — no gating, no sign-up required |
| **transformers version** | >=4.40 recommended (no strict minimum; latest stable) |
| **Dependencies needed** | transformers>=4.40, accelerate (see A5) |
| **Purpose** | Relative monocular depth estimation on intraoral images (experimental) |
| **Modules** | DentaDepth |
| **Note** | Outputs relative depth only — not 3D reconstruction, not clinical measurement |

**When authorized:**
```bash
.venv\Scripts\python.exe -m pip install transformers accelerate
# Then in Python:
# from transformers import pipeline
# pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
```
Or download weights locally:
```bash
python -c "from transformers import AutoModelForDepthEstimation; AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf').save_pretrained('weights/depth_anything_v2_small')"
```

---

## A3 — rfdetr Package + RF-DETR Small Checkpoint

| Field | Value |
|---|---|
| **Package** | rfdetr v1.12.1 |
| **PyPI** | https://pypi.org/project/rfdetr/ |
| **HuggingFace base** | Roboflow/rf-detr-small |
| **License** | Apache 2.0 ✓ (Small, Medium, Large; Atto/Femto/Pico/XL use Roboflow PML 1.0) |
| **Python** | >=3.10 ✓ (we have 3.11.9) |
| **Install** | `pip install rfdetr` |
| **Checkpoint** | Auto-downloaded on first use via `RFDETRSmall()` — no manual download needed |
| **Approx. size** | ~200 MB total (package + checkpoint) |
| **Purpose** | Enable DentaDetect module; evaluate pretrained RF-DETR Small on dental images |
| **Modules** | DentaDetect |

**Important note on original checkpoint:** RF-DETR was first released March 2025. If the original DentaIA repository contains an RF-DETR checkpoint, it must be a version from 2025+. Please confirm:
1. Does the original DentaIA repo have a pretrained RF-DETR checkpoint?
2. If yes, provide its path so it can be copied (not modifying the repo) to `runs/dentadetect/pretrained/`.
3. If no, `RFDETRSmall()` will auto-download `Roboflow/rf-detr-small` on first use.

**When authorized:**
```bash
.venv\Scripts\python.exe -m pip install rfdetr
# Checkpoint auto-downloads on first RFDETRSmall() call
# Then: .venv\Scripts\python.exe -B scripts/train_all.py --module dentadetect
```

---

## A5 — transformers + accelerate Packages

| Field | Value |
|---|---|
| **Packages** | transformers, accelerate |
| **Source** | PyPI |
| **License** | Apache 2.0 ✓ |
| **Install** | `pip install transformers accelerate` |
| **Required by** | A2 (DentaDepth) |
| **Approx. size** | ~500 MB installed |
| **Compatibility** | PyTorch 2.14.1+cu126 ✓ (transformers supports torch 2.x) |

---

## A6 — DentaLesionSeg: Lesion Mask Dataset

| Field | Value |
|---|---|
| **Status** | No suitable public dataset identified for intraoral caries SEGMENTATION masks |
| **Why** | Most public dental datasets are: X-ray based / classification only / bounding boxes |
| **Recommended approach** | Manual annotation of intraoral photos using Label Studio or CVAT |
| **Annotation target** | Binary masks for caries/lesion areas on tooth surfaces |
| **Minimum viable** | ~200 annotated images for initial training |
| **License** | Custom (project-owned annotations) |
| **Modules** | DentaLesionSeg |

**Closest confirmed datasets (academic, not intraoral photos):**

| Dataset | URL | License | Notes |
|---|---|---|---|
| Children's Dental Panoramic Radiograph Dataset (Scientific Data 2023) | https://doi.org/10.1038/s41597-023-02237-5 | CC BY 4.0 | 100 patients ages 2–13 (**pediatric**), caries masks, panoramic X-rays |
| STS-Tooth (Zenodo) | https://zenodo.org/records/10597292 | CC BY 4.0 | 4,000 images, 900 masks, multi-modal — not intraoral |

**Potential intraoral candidate (requires manual verification — Kaggle requires login):**

| Dataset | URL | License | Notes |
|---|---|---|---|
| pawanvalluri/dental-segmentation (Kaggle) | https://www.kaggle.com/datasets/pawanvalluri/dental-segmentation | Unknown | Referenced by ALZ-11/dental-segmentation U-Net; described as "clinical dental photography" with 5-class pixel segmentation including caries. License and pediatric status unconfirmed — requires manual inspection. |

**Action needed for A6:** Manually verify `pawanvalluri/dental-segmentation` on Kaggle:
1. Check if images are intraoral photos (not X-rays)
2. Confirm license is compatible with academic non-commercial use
3. Confirm annotations are pixel masks (not bounding boxes)
4. If confirmed, request authorization to download

**No confirmed public intraoral photo lesion mask dataset was found in the systematic search.**

**Recommended approach:**
1. When IOP-Compass is authorized, annotate lesion areas on the 25 intraoral images as a starting point.
2. Use Label Studio (self-hosted, free) or CVAT for polygon annotation.
3. The Children's Dental dataset (CC BY 4.0, pediatric) can serve as reference for annotation standards even though it's X-rays.

**Minimum viable training set:** ~200 annotated intraoral images with binary lesion masks.

---

## A7 — DentaQuality: Labeled Quality Dataset

| Field | Value |
|---|---|
| **Status** | No standard public dataset for intraoral photo quality labels |
| **Recommended approach** | Label existing intraoral images as acceptable/unacceptable using quality criteria |
| **Labels needed** | {acceptable, blurry, overexposed, underexposed, low_contrast, obstructed} |
| **Minimum viable** | ~500 labeled images for MobileNetV3 classifier |
| **License** | Custom (project-owned annotations) |
| **Modules** | DentaQuality (MobileNetV3 phase) |

**Current status:** Rules phase (PIL+numpy blur/brightness/contrast checks) is OPERATIONAL. MobileNetV3 phase blocked only on labeled data — not a hardware or dependency issue.

**Standard approach (confirmed by research):** Use DentaQuality rules to auto-label intraoral images as pseudo-labels, have a professional review ambiguous cases, then train MobileNetV3 on the reviewed set. No external dataset required.

---

## Space requirements (all items combined)

| Item | Size | Available on D:\ |
|---|---|---|
| A1 IOP-Compass | ~200 MB | Already downloaded |
| A2 Depth weights | ~99 MB | Needed |
| A3+A4 rfdetr package + checkpoint | ~200 MB | Needed |
| A5 transformers+accelerate | ~500 MB | Needed |
| **Total new** | **~800 MB** | — |
