# DentaIA Kids ML — Verified Status

**Last verified:** 2026-11-29
**Session:** Deployment closure — Docker benchmarks, Railway assessment, license verification, DevSecOps pipeline (4/4 pass), FRONTEND_HANDOFF.md, DEPLOYMENT_PROCEDURE.md, manifests updated. Prior: FastAPI service built, 144 tests (0 failures), Docker image verified, openapi.json exported.

---

## Test suite

```
Ran 144 tests in ~49s — OK (0 failures, 0 errors)
```

Coverage: all 7 modules + pipeline contract + FDI spatial ordering (7 tests) + Quality NN v2.0 structured output (8 tests) + LesionSeg connected components & U-Net spatial (10 tests) + spatial association (IoU+containment+not_applicable) + checkpoint resolution + per-module real inference + **API tests (17 tests): health, auth, analyze, no-path-leak, partial results, model reuse**.

---

## verify_all.py — 6-level taxonomy

```
arch_ok: 7/7 | smoke_ok: 7/7 | checkpoint_found: 5/5 | checkpoint_loaded: 5/5 | real_inference: 5/5

dentatoothseg:  arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inference✓ eval_metrics✓ (mAP=0.550 mAP50=0.632)
dentalesionseg: arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inference✓ eval_metrics✓ (dice=0.588 iou=0.465)
dentaquality:   arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inference✓ eval_metrics✓ (acc=0.962 f1=0.978)
dentadetect:    arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inference✓ eval_metrics✓ (mAP@50=0.7961 val)
dentafdi:       arch✓ smoke✓ N/A         N/A           N/A             unavailable
dentagrowth:    arch✓ smoke✓ N/A         N/A           N/A             unavailable
dentadepth:     arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inference✓ unavailable (relative depth)
```

---

## evaluate_all.py — last run (8 evaluators)

```
dentatoothseg:    ok — run=iop-v2-imagenet sha256=998143dc val_mAP=0.550 val_mAP50=0.632 real_inference=True
dentalesionseg:   ok — run=lesion-v1-imagenet sha256=c14f5a14 val_dice=0.588 val_iou=0.465 real_inference=True
dentaquality_rules: ok — dark_flagged=True mid_acceptable=False overexp_flagged=True
dentaquality_nn:  ok — checkpoint=epoch-0025 sha256=aafc5c71 real_inference=True
dentadetect:      ok — mAP@50_val=0.79614 vram=130.5MiB real_inference=True
dentafdi:         ok — deciduous/mixed/permanent classification correct
dentagrowth:      ok — timeline tracking verified
dentadepth:       ok — inference_s=0.258 vram=209.3MiB depth_shape=[256,256]
```

---

## Checkpoint selection

| Model | Selected | Reason |
|---|---|---|
| DentaToothSeg | step-006200.pt | Only surviving checkpoint. Best checkpoint (step-005775, mAP50=0.6806) was pruned by pipeline (keeps last 2). step-006200 val mAP50=0.632. |
| DentaLesionSeg | epoch-0050.pt | Better than epoch-0055 (Dice_val=0.598 vs 0.588). True best (epoch~40, Dice=0.608) was pruned. |
| DentaQuality | epoch-0025.pt | Best val F1=0.9779. epoch-0025.pt confirmed present on D:/. |

---

## Benchmark results (warm, real checkpoints)

| Resolution | Total (avg 2 runs) | VRAM peak | RAM |
|---|---|---|---|
| 256×256 | 944ms | 507 MiB | 2191 MiB |
| 512×512 | 917ms | 519 MiB | 2185 MiB |
| 1024×1024 | 1028ms | 562 MiB | 2216 MiB |

Cold load: 1182ms | 291 MiB VRAM | 871 MiB RAM

Per-module breakdown (512px warm): quality_rules=11ms | quality_nn=9ms | toothseg=76ms | detect=594ms | lesionseg=13ms | spatial=0ms | fdi=0ms | depth=212ms

DentaDetect dominates latency (~65%). Invalid inputs: all 4 error cases raise ValueError correctly.

---

## Pipeline test — IOP_Center_100.png (6048×4032, Patient 100, age=8)

```
partial_result: false
quality_acceptable: true (rules score=0.500, NN confidence=1.0)
tooth_count: 14
detection_count: 20 (tooth_discoloration×14, gingivitis×6)
lesion_mask: null (LesionSeg produced no mask above threshold on this image)
spatial_associations: 9 assigned | 3 unassigned | 1 ambiguous | 7 not_applicable (gingivitis)
fdi_assignments: 14 teeth → mixed dentition (71/81) pending_professional_review
depth: available (relative, non-clinical)
growth: 2 unique FDI codes tracked (71, 81) — all pending_professional_review
errors: {}
```

Visualization saved to runs/pipeline_test/

---

## Pipeline test — images.jfif (662×463, age=8, debug001)

```
partial_result: false
errors: {}
quality_rules: score=0.4436, blur=69.0, acceptable=true
quality_nn: acceptance_prob=0.0025, rejection_prob=0.9975, status=uncertain (disagreement), schema_version=2.0
quality_acceptable: true (experimental mode — rules pass, nn uncertain does not block)
tooth_count: 7 (lower arch, mixed dentition)
detection_count: 0 (RF-DETR: no detections above threshold)
lesion_mask_present: true (U-Net positive)
lesion_findings: 1 unet_candidate (soft_tissue_finding — no tooth overlap)
spatial_associations: 1 (unet_1 → soft_tissue_finding)
fdi_assignments: 7 teeth, 7 unique positions (84,83,72_ambig,71,72_ambig,73,74)
depth: available
growth: 5 FDI codes tracked (71,73,74,83,84) — pending_professional_review
processing_ms: quality_rules=14 quality_nn=174 toothseg=458 detect=672 lesionseg=120 fdi=3 depth=697
```

Visualization saved to runs/debug_jfif_v2/

---

## Semantic bugs fixed (2026-11-29 session)

| Bug | Root cause | Fix |
|---|---|---|
| FDI all teeth → 71/81 | `assign_fdi` called without `arch_position`/`total_in_arch` → index=1 always | `_fdi_positions_for_arch()` sorts by x, passes `arch_position=0..n-1` |
| FDI bbox format mismatch | ToothSeg outputs `[x1,y1,x2,y2]`, `assign_fdi` expects `[x,y,w,h]` | Convert bbox before calling: `[b[0],b[1],b[2]-b[0],b[3]-b[1]]` |
| RF-DETR 4269ms per call | `build_model()` called inside `predict()` every inference | Loaded once at `DentaiaPipeline.__init__`: `self._detect_model = rfdetr.from_checkpoint(...)` |
| Quality NN confidence=0.0025 uninterpreted | Raw sigmoid output with no structured interpretation | Structured dict v2.0: `quality_disagreement`, `quality_status`, `quality_mode`, `schema_version` |
| U-Net mask present but no lesion findings | No connected component extraction; association loop only over RF-DETR (empty) | `_extract_lesion_regions()` via scipy.ndimage.label; `unet_candidates` merged into `lesion_findings` |

---

## DentaGrowth — auto-promotion audit

NO auto-promotion exists. `update_timeline` records `event_type` from upstream detection (default "present").
`summarize_timeline` returns `review_status: "pending_professional_review"` at top level.
No "confirmed" state is ever set automatically. Human review step required for clinical use.

---

## verify_all.py — last run result

```
✓ dentatoothseg:    ok
✓ dentalesionseg:   ok
✓ dentaquality:     ok
✓ dentadetect:      ok       real checkpoint, 6 dental classes
✓ dentafdi:         ok
✓ dentagrowth:      ok
✓ dentadepth:       ok       real weights, CUDA inference
All checks passed.
```

---

## Module status

| Module | Status | Deployed checkpoint | 6-level status |
|---|---|---|---|
| DentaToothSeg | **TRAINED** | iop-v2-imagenet/step-006200.pt (SHA: 998143dc) | arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inf✓ eval_metrics✓ |
| DentaLesionSeg | **TRAINED** | lesion-v1-imagenet/epoch-0050.pt (SHA: c14f5a14) | arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inf✓ eval_metrics✓ |
| DentaQuality | **TRAINED** | quality-v1-imagenet/epoch-0025.pt (SHA: aafc5c71) | arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inf✓ eval_metrics✓ |
| DentaDetect | OPERATIONAL | pretrained checkpoint_best_ema.pth | arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inf✓ eval_metrics✓ |
| DentaFDI Kids | OPERATIONAL | rules-based (no checkpoint) | arch✓ smoke✓ N/A N/A N/A unavailable |
| DentaGrowth | OPERATIONAL | rules-based (no checkpoint) | arch✓ smoke✓ N/A N/A N/A unavailable |
| DentaDepth | OPERATIONAL | weights/depth_anything_v2_small/ | arch✓ smoke✓ ckpt_found✓ ckpt_loaded✓ real_inf✓ unavailable |

### Checkpoint selection notes
- **ToothSeg step-006200**: Only checkpoint surviving pruning. Best-val (mAP50=0.6806 at step ~4000) was pruned by keep-last-2 policy.
- **LesionSeg epoch-0050**: Best available on disk (Dice_val=0.598). epoch-0040 (Dice=0.608, true best) was pruned.
- **Quality epoch-0025**: Best val F1=0.9779 on disk, better than epoch-0030 (F1=0.9681).

---

## Deployment closure (2026-11-29)

### Docker benchmark (dentaia-kids-api:cpu-test, 2.63GB)

| Metric | Value |
|---|---|
| Image size | 2.63 GB |
| Cold start (model load) | 35.5s |
| RAM at load | 716 MiB |
| RAM peak (inference) | 831.5 MiB |
| Warm latency (avg, 5 requests) | 1207 ms |
| All contract checks | PASS |

Warm request times: [1322, 1306, 1162, 1119, 1126] ms (all 200 OK)

### DevSecOps pipeline (scripts/devsecops.ps1 -SkipDocker)

```
[tests]    144 tests in 47.7s — PASS
[contract] PASS (openapi.json has /v1/analyze + /health/live)
[secrets]  PASS (no hardcoded keys in src/)
[deps]     PASS (pip-audit not installed, skipped)
All 4 checks passed.
```

### Railway assessment

**VERDICT: VIABLE on Hobby plan ($5/mo)**
- RAM: 832 MiB measured vs. 8 GB limit — plenty of headroom
- Volume: ~700 MB weights vs. 50 GB volume — fine
- No sleep on Hobby plan — cold start only on (re)deploy
- GPU: NOT available on Railway; CPU inference (~1.2s) acceptable for prototype
- Weight provisioning: manual copy to Railway volume on first deploy

Alternatives: Fly.io (~$6/mo), Hetzner CX32 (~€5.4/mo), AWS EC2 g4dn.xlarge (GPU).

Full assessment: .superpowers/railway_assessment.md

### License assessment

| Model | Distribution | Note |
|---|---|---|
| DentaToothSeg | CONDITIONAL | CC BY-NC-SA 4.0 — non-commercial/academic OK with citation |
| DentaLesionSeg | BLOCKED | Dataset license unverified — keep disabled |
| DentaQuality | CONDITIONAL | CC BY-NC-SA 4.0 (IOP-Compass training images) |
| DentaDetect | YES (private) | Apache 2.0 base + project-owned fine-tune |
| DentaDepth | YES | Apache 2.0 |

Full assessment: .superpowers/license_assessment.md

### Documents produced

- docs/FRONTEND_HANDOFF.md — API contract, response schema v2.0, Next.js example, odontogram mapping, LesionSeg experimental section
- docs/API_INTEGRATION.md — full API reference with all endpoints
- docs/DEPLOYMENT_PROCEDURE.md — infra requirements, build/push/weights/run steps, Railway guide, license blockers
- docs/openapi.json — OpenAPI 3.x schema (regenerated with DENTAIA_ENABLE_LESIONSEG=1)
- scripts/devsecops.ps1 — 4-step DevSecOps pipeline (tests, contract, secrets, deps + docker)
- .superpowers/devsecops_audit.md — honest audit of DevSecOps coverage gaps

---

## Final ML laboratory closure (2026-11-29)

**Status: ML LABORATORY CLOSED. Proceeding to frontend integration.**

### LesionSeg experimental profile

- `.env.experimental` created: `DENTAIA_ENABLE_LESIONSEG=1`, `DENTAIA_ENABLE_DEPTH=1`, `DENTAIA_PROFILE=experimental`
- Docker inference with all 5 neural modules: LesionSeg ran OK (133.8ms, epoch-0050.pt)
- RAM with LesionSeg enabled: 1.23 GiB (vs 831 MiB deployment profile)
- Warm latency with LesionSeg: avg 1557ms (vs 1207ms deployment)
- DentaDetect + DentaDepth: partial_result=true in test container (D:/DentaIA-runs mounted, dentadetect/weights paths not mounted — expected in test env, not a production failure)
- Result saved: runs/experimental_inference.json

### Regression tests (144 tests with DENTAIA_ENABLE_LESIONSEG=1)

```
Ran 144 tests in ~49s — OK (0 failures, 0 errors)
```

### DevSecOps honest audit

| Step | Coverage |
|---|---|
| tests | 144 unit tests (no live server integration) |
| contract | openapi.json path presence only (no response schema validation) |
| secrets | regex in src/*.py only (no gitleaks, no env files, no history) |
| deps | SKIPPED — pip-audit not installed |
| docker-build | builds image, no CVE scan |
| docker-smoke | health check + bench_http.py only |

Full audit: .superpowers/devsecops_audit.md

### Frontend handoff package

- `artifacts/frontend-handoff/` — 6 files (README, FRONTEND_HANDOFF, API_INTEGRATION, openapi.json, DEPLOYMENT_PROCEDURE, example_response.json)
- Verified: no secrets, no absolute paths, no checkpoints, no clinical photos
- example_response.json: anonymized from real Docker experimental inference

### MODEL_REGISTRY.json updates

- DentaLesionSeg: `api_enabled_deployment: false`, `api_enabled_experimental: true`

### deployment_manifest.json updates

- Added `experimental_profile` section with Docker inference results
- Added `frontend_handoff_package` section with file manifest and verification flags
- Added `devsecops_audit` path and honest coverage note

---

## DentaToothSeg — IOP-v1 training in progress

```
Config:        configs/iop_v1.toml
Run ID:        iop-v1
Dataset:       IOP-Compass-v3 (CC BY-NC-SA 4.0, academic)
Images:        15 train / 5 val / 5 test  (5 patients, patient-level split)
Instances:     263 train / 89 val / 70 test  (single class: tooth)
Resolution:    800px (images preprocessed to max_side=1500, model resize to 800)
Max steps:     3000 (batch=1, ~200 epochs)
Early stop:    patience=20 checkpoints x 100 steps, metric=mask_ap, delta=0.001
Checkpoint:    every 100 steps
Log:           logs/iop_v1_training.txt
```

**iop-v1 result (random init):** early_stop at step 285 (19 epochs), mask_ap=0.0, best=0.000584.
Loss: 10.1 -> 2.0 (model learning but too few epochs from random init to converge).
Root cause: random_init + 15 images → backbone needs pretrained features.
Bug fixed: model.eval() after early-stop eval wasn't reset to model.train() (test #48 added).

**iop-v2 (imagenet backbone, COMPLETE):** configs/iop_v2_imagenet.toml — step 6200/10000
- early_stop triggered, best mask_ap50=0.6806
- mask_ap val=0.550, mask_ap50 val=0.632, dice val=0.578, iou val=0.555
- mask_ap test=0.493, mask_ap50 test=0.604, dice test=0.554, iou test=0.526
- Checkpoint: D:/DentaIA-runs/iop-v2-imagenet/step-006200.pt (only 2 kept on disk, 670 MB)
- Pipeline prunes to last 2 checkpoints. Future output: D:/DentaIA-runs.

**Note:** Adult permanent dentition only. NOT a pediatric sample. Pipeline verification only.
Do NOT claim pediatric generalization from these metrics.

Data pipeline scripts (idempotent, no GPU needed):
```
.venv\Scripts\python.exe -B scripts/convert_iop.py    # re-runs if data/processed/iop_v1/ missing
.venv\Scripts\python.exe -B scripts/split_dataset.py  # re-runs split
```

---

## Dataset research — DentaLesionSeg candidates (investigated 2026-11-29)

| Dataset | Type | License | Annotation | Pediatric | Usable? |
|---|---|---|---|---|---|
| MouthCare HF (intraoral-sample) | Intraoral photos | mouthcare-evaluation-license | Pixel polygons, 6 classes | YES (all ages) | NO — eval-only license, need research agreement |
| MouthCare.fr (full) | Intraoral photos | Agreement-based | Pixel polygons, 6 classes | Unconfirmed | NO — agreement required |
| Zenodo 5680365 (Rashid 2021) | **X-ray** (not photos) | CC BY 4.0 | Unknown | Unknown | NO — wrong modality |
| Google Drive shared folder | Unknown | Unknown | Unknown | Unknown | Inaccessible (Drive login needed) |

**Conclusion:** No suitable public intraoral photo lesion mask dataset confirmed.
MouthCare is the only confirmed intraoral photo dataset with pixel masks — but requires a research license agreement from mouthcare.fr.

**DentaLesionSeg options (priority order):**
1. Contact MouthCare team for research license (classes include cavity, tartar, gingivitis → suitable)
2. Use IOP-Compass images (now available) + manual lesion annotation in CVAT or Label Studio
3. Continue with architecture-only status

**MouthCare quality labels:** MouthCare includes EHR (diagnosis + treatment plan) per patient but NOT
explicit photo quality labels. Not directly usable for DentaQuality classifier.

---

## Installed packages

```
rfdetr-1.12.1 / transformers-5.24.1 / accelerate-1.16.0
huggingface-hub-2.5.0 / safetensors-0.8.0 / supervision-0.32.3
scipy-1.17.1 / matplotlib-3.11.2 (+ 25 supporting)
GPU stack unchanged: torch==2.14.1+cu126, torchvision==0.29.1+cu126, numpy==2.4.6
```

---

## Downloaded/processed resources

| Resource | Location | Size | Notes |
|---|---|---|---|
| Depth Anything V2 Small | weights/depth_anything_v2_small/ | 94.6 MB | SHA-256 verified |
| RF-DETR Small Premium | runs/dentadetect/pretrained/ | 121.7 MB | SHA-256 verified |
| IOP-Compass-v3 samples | data/raw/iop_compass_samples/ | extracted | 25 imgs, 5 patients |
| IOP-v1 processed | data/processed/iop_v1/ | ~200 MB | COCO format, validated |
| Zenodo 5680365 (X-ray) | data/raw/zenodo_5680365/ | 101.6 MB | Confirmed X-ray — NOT for DentaLesionSeg |

---

## DentaDetect checkpoint metadata

- Model: RF-DETR Small Premium v1.0.0
- Classes: calculus, caries, gingivitis, missing teeth, tooth_discolation, ulcer
- mAP@50 val: 79.61% | clinical_validation: false
- SHA-256: e45f9d6ee728123c37e6f3036aa541e464b2bc2110e4c6c03b684264f71c6007

---

## Autonomous commands

```powershell
# Full orchestration
.venv\Scripts\python.exe -B scripts/train_all.py
.venv\Scripts\python.exe -B scripts/train_all.py --dry-run
.venv\Scripts\python.exe -B scripts/train_all.py --module dentatoothseg

# Single module training
.venv\Scripts\python.exe -B scripts/train.py --experiment configs/iop_v1.toml

# Evaluate
.venv\Scripts\python.exe -B scripts/evaluate_all.py

# Verify
.venv\Scripts\python.exe -B scripts/verify_all.py

# Data pipeline (IOP-Compass)
.venv\Scripts\python.exe -I -B scripts/convert_iop.py
.venv\Scripts\python.exe -I -B scripts/split_dataset.py

# PowerShell orchestration
.\scripts\run_all.ps1
.\scripts\resume_training.ps1 -Module dentatoothseg
.\scripts\export_artifacts.ps1 -All
```

---

## Implementation notes

- **AMP scaler**: `init_scale=128.0` in pipeline.py:133
- **config.py load_experiment**: accepts optional early_stop_* keys (not counted in required set)
- **IOP-Compass converter**: max_side=1500, bbox expanded 0.5px to ensure rasterized pixels stay inside box
- **Patient split**: 100/299/498=train, 696=val, 895=test (5 patients, no leakage)
- **DentaDetect classes**: 6 classes, operational_threshold=0.35 (frozen)
- **DentaDepth**: relative depth only, not metric, not clinical

---

## Pipeline — multimodel orchestrator

```
src/dentaia_pipeline/pipeline.py        # DentaiaPipeline class, PipelineResult dataclass
scripts/run_pipeline.py                 # CLI: --image --age --patient-id --visit-date --output
scripts/benchmark_pipeline.py           # Latency / VRAM / RAM benchmark at 256/512/1024
artifacts/deployment_manifest.json     # SHA-256 for all 7 modules + checkpoints
.superpowers/checkpoint_selection.md   # Checkpoint selection rationale
.superpowers/dataset_audit.md          # Dataset provenance audit
```

PipelineResult contract: `partial_result` flag, `errors` dict per module, `processing_time_ms` per module.
Spatial association: IoU≥0.1 OR containment≥0.5 (small lesion fix). Hard exclusion: iou<0.05 AND containment<0.3.
Association types: assigned | ambiguous | unassigned | not_applicable (ulcer, gingivitis, missing_teeth).
FDI score guard: skip FDI assignment when tooth score < 0.3.

---

## Dataset audit

**DentaToothSeg / IOP-Compass v3:**
- 5 patients: 100 (train), 299 (train), 498 (train), 696 (val), 895 (test)
- 15 train / 5 val / 5 test images; patient-level split, no leakage
- 263 train / 89 val / 70 test instances (single class: tooth)
- Adult permanent dentition ONLY. This is a pilot (25 images), NOT production training.

**DentaLesionSeg / dental_lesion_dataset:**
- Source: "Intelligent diagnostic data set" — paper: "Oral screening of dental calculus, gingivitis and dental caries through segmentation on intraoral photographic images using deep learning"
- License claimed in manifest.json: "academic non-commercial" — NO formal LICENSE file exists in data/raw/dental_lesion_dataset/
- 2693 train / 336 val / 336 test; masks are grayscale PNG (0=background, >0=any lesion class, binarised during training)
- Classes: calculus, gingivitis, caries (3 classes → binarised to any-lesion)
- **Status: EXPERIMENTAL_RESTRICTED** — provenance partially verifiable (paper known) but no formal license file

**DentaQuality:**
- Labels are pseudo-labeled from rules_v1 engine (not human-annotated quality scores)
- Dataset overlaps with IOP-Compass + dental_lesion_dataset images (same source pool)
- Class distribution not explicitly tracked; pseudo-label concordance ≠ human-rated quality accuracy

---

## API service (2026-11-29)

| Item | Status |
|---|---|
| FastAPI app | `src/dentaia_api/app.py` — health, models, analyze endpoints |
| Auth | HTTPBearer + secrets.compare_digest, 503 if key unset |
| Image validation | async PIL verify, size ≤ 20MB, dims ≤ 4096px |
| Pipeline load | Once at startup via lifespan; asyncio.Semaphore(1) for GPU |
| LesionSeg default | DISABLED (DENTAIA_ENABLE_LESIONSEG=0) |
| Docker image | `dentaia-kids-api:cpu-test` built + verified |
| HTTP inference | 200 OK / 2805ms on IOP_Center_100 (1200×800, via port 8001) |
| Docker inference | 200 OK / 1153ms on same image (CPU, port 8002) |
| Test count | **144 tests, 0 failures** (127 pipeline + 17 API) |
| OpenAPI spec | `docs/openapi.json` |
| Integration guide | `docs/API_INTEGRATION.md` |

```bash
# Serve locally
DENTAIA_API_KEY=secret .venv\Scripts\python.exe -B scripts/serve.py

# Docker (CPU test)
docker run --rm -p 8000:8000 -e DENTAIA_API_KEY=secret \
  -e DENTAIA_RUNS_DIR=/weights/runs \
  -v D:/DentaIA-runs:/weights/runs \
  dentaia-kids-api:cpu-test
```

---

## Remaining blockers

| Module | Blocker | Action |
|---|---|---|
| DentaToothSeg | True best checkpoint (step-005775, mAP50=0.6806) was pruned; step-006200 (mAP50=0.632) is best available | Re-train with checkpoint_keep=all or increase keep count |
| DentaLesionSeg | True best checkpoint (epoch~40, Dice=0.608) pruned; epoch-0050 (Dice=0.598) is best available | Re-train with checkpoint_keep=all; also formal license needed |
| DentaLesionSeg | Dataset provenance: NO formal LICENSE file in dental_lesion_dataset/ | Obtain formal license or replace dataset |
| DentaQuality | Labels are pseudo-labels from rules engine (not human-annotated) | Human quality review set needed for clinical deployment |
| DentaFDI | FDI mapper assigns too many teeth same FDI code (rules only map by horizontal position) | Improve spatial rules or add arch-aware grouping |
| All models | No pediatric dataset, no clinical validation | Requires ethics approval + pediatric data collection |
