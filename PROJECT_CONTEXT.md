# DentaIA Kids ML — Project Context

**Academic project — USIL Ingeniería de Sistemas de Información. Non-commercial.**
Dental follow-up for children 6–12 via intraoral photos. Supervised by professionals.

## Scope

This repo is the **ML/CV laboratory only**.
Frontend (Next.js), Supabase backend, and Vercel deployment are in a separate repo.
Backend integration via JSON contracts (see §Contract below).

## Hardware

- Intel Core i5-12400F, 16 GB RAM
- NVIDIA RTX 3060 12 GiB VRAM
- Python 3.11.9, PyTorch 2.14.1+cu126, CUDA 12.6

## Seven approved modules

### 1. DentaToothSeg
- **Arch**: Mask R-CNN ResNet-50-FPN (torchvision)
- **Task**: Instance segmentation of individual teeth
- **Input**: Intraoral RGB image
- **Output**: boxes, masks, scores, labels per tooth instance
- **Status**: Pipeline complete. Synthetic smoke passed. Blocked on IOP-Compass authorization.
- **Source**: `src/dentatoothseg/`

### 2. DentaLesionSeg
- **Arch**: U-Net ResNet-34 (torchvision encoder, custom decoder)
- **Task**: Binary lesion segmentation (caries surface, etc.)
- **Input**: RGB image (H, W divisible by 32)
- **Output**: logits (1, H, W) → binary mask after sigmoid+threshold
- **Status**: Architecture complete, synthetic forward pass OK. BLOCKED: no lesion dataset.
- **Source**: `src/dentalesiionseg/`

### 3. DentaQuality
- **Arch**: PIL+numpy rules (blur/brightness/contrast). MobileNetV3-Small planned.
- **Task**: Image quality assessment
- **Input**: numpy array or PIL Image (RGB)
- **Output**: QualityResult (quality_score, issues, acceptable)
- **Status**: OPERATIONAL (rules phase).
- **Source**: `src/dentaquality/`

### 4. DentaDetect
- **Arch**: RF-DETR Small
- **Task**: Dental object detection (bounding boxes)
- **Status**: BLOCKED. RF-DETR not installed; pretrained checkpoint not downloaded.
- **Source**: `src/dentadetect/`

### 5. DentaFDI Kids
- **Arch**: Rule engine (anatomical position → FDI notation)
- **Task**: Mixed dentition FDI code assignment (deciduous + permanent)
- **Input**: bbox, image dims, arch position, patient age
- **Output**: FDIResult (fdi_candidates, dentition, quadrant, confidence)
- **Status**: OPERATIONAL
- **Source**: `src/dentafdi/`

### 6. DentaGrowth
- **Arch**: Rule engine (sequential visit records)
- **Task**: Longitudinal tracking of tooth presence/absence
- **Input**: PatientTimeline + per-visit detections
- **Output**: Timeline summary with event history
- **Status**: OPERATIONAL
- **Source**: `src/dentagrowth/`

### 7. DentaDepth
- **Arch**: Depth Anything V2 Small (HuggingFace transformers)
- **Task**: Relative monocular depth estimation (experimental, non-clinical)
- **Status**: BLOCKED. Pretrained weights not downloaded (Apache 2.0 pending).
- **Source**: `src/dentadepth/`

## Inference contract (v1.0)

All modules produce a JSON-serialisable dict with at minimum:
```json
{
  "schema_version": "1.0",
  "image_id": ...,
  "run_id": ...,
  "model_name": ...,
  "model_version": ...,
  "image_width": ...,
  "image_height": ...,
  "instances": [{
    "instance_id": ...,
    "category": ...,
    "bbox": [...],
    "score": ...,
    "mask": ...,
    "fdi": null,
    "review_status": "pending_professional_review"
  }]
}
```

**FDI may be null** when DentaFDI Kids is not invoked.
**score ≠ clinical probability of disease.**

## Key paths

| Path | Purpose |
|---|---|
| `configs/integration_v3.toml` | Phase 3 synthetic integration (3 steps) |
| `configs/training_pipeline.toml` | Central orchestrator config |
| `runs/synthetic-integration-v2/` | Completed v2 integration (AMP fixed) |
| `scripts/integrate_phase3.py` | Full v3 integration: train+eval+reload+infer+contract |
| `scripts/train_all.py` | Orchestrator |
| `scripts/verify_all.py` | Module smoke check |

## AMP fix (applied in v2)

Default `init_scale=65536` caused non-finite gradients in first backward pass with
Mask R-CNN on small synthetic batches. Fixed by setting `init_scale=128` in
`pipeline.py` line 133. This is the documented and verified fix.
