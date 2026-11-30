# DentaIA Kids ML - Frontend Handoff
Version: 1.0.0 | Date: 2026-11-29

## Architecture

```
Browser → Next.js Server (API Route) → DentaIA ML Service (FastAPI) → PipelineResult v2.0
```

The ML service runs as a standalone FastAPI container.
**Next.js MUST call it from server-side only** (API routes / server actions).
**Never expose `DENTAIA_API_KEY` to the browser.**

---

## Base URL

```
DENTAIA_ML_URL=http://localhost:8000        # local dev
DENTAIA_ML_URL=http://dentaia-kids-api:8000 # Docker Compose internal network
DENTAIA_ML_URL=https://<remote-host>:8000   # production
```

---

## Authentication

All endpoints **except `/health/live`** require:
```
Authorization: Bearer <DENTAIA_API_KEY>
```

This is a server-to-server secret. Set it only in Next.js server environment variables.

---

## Endpoints

### GET /health/live
No auth. Use for load balancer probes.
```json
{"status": "ok"}
```

### GET /health/ready
Auth required. Returns 503 until all models are loaded (~35s cold start).
```json
{"status": "ready", "models_loaded": true}
```

### GET /v1/models
Auth required. Returns enabled model list with checkpoint hash prefixes.
```json
{
  "models": [
    {"id": "dentatoothseg", "enabled": true, "version": "iop-v2-imagenet", "sha256_prefix": "998143dc"},
    {"id": "dentadetect",   "enabled": true, "version": "pretrained-premium", "sha256_prefix": "e45f9d6e"},
    {"id": "dentaquality",  "enabled": true, "version": "quality-v1-imagenet", "sha256_prefix": "aafc5c71"},
    {"id": "dentadepth",    "enabled": true, "version": "depth-anything-v2-small", "sha256_prefix": "N/A"},
    {"id": "dentalesionseg","enabled": false,"version": "disabled-unverified-license", "sha256_prefix": null}
  ]
}
```

### POST /v1/analyze
Auth required. `Content-Type: multipart/form-data`

**Form fields:**
| Field | Type | Required | Description |
|---|---|---|---|
| `image` | file | YES | JPEG/PNG/WEBP, max 20MB, max 4096×4096px |
| `request_data` | string (JSON) | YES | Analysis parameters (see below) |

**`request_data` JSON:**
```json
{
  "age": 8,
  "image_id": "img-001",
  "visit_id": "visit-001",
  "request_id": "uuid-for-idempotency",
  "intraoral_view": "full_arch",
  "orientation": "lower",
  "analysis_mode": "experimental"
}
```

| Field | Required | Values | Notes |
|---|---|---|---|
| `age` | No | int (years) | Used for FDI dentition inference |
| `image_id` | No | string | Echoed in response for correlation |
| `visit_id` | No | string | For multi-visit tracking |
| `request_id` | No | string | For idempotency / logging |
| `intraoral_view` | No | `full_arch`, `anterior`, `posterior_right`, `posterior_left`, `unknown` | Improves FDI assignment |
| `orientation` | No | `upper`, `lower`, `unknown` | Improves FDI arch detection |
| `analysis_mode` | No | `deployment` (default), `experimental` | In deployment mode, quality rejection blocks analysis. In experimental mode, analysis continues with warnings. |

---

## Response Schema (v2.0)

Real example from IOP test image (anonymized):

```json
{
  "schema_version": "1.0",
  "run_id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
  "image_id": "img-001",
  "analysis_status": "complete",
  "processing_time_ms": {
    "dentaquality_rules": 32.3,
    "dentaquality_nn": 176.9,
    "dentatoothseg": 603.9,
    "dentadetect": 770.3,
    "spatial_association": 0.3,
    "dentafdi": 2.5,
    "dentadepth": 912.9,
    "total": 2539.7
  },
  "quality": {
    "rules_acceptable": true,
    "neural_acceptable": true,
    "quality_status": "accepted",
    "quality_disagreement": false,
    "acceptance_probability": 1.0,
    "rejection_probability": 0.0,
    "prediction_confidence": 1.0,
    "rejection_reasons": [],
    "schema_version": "2.0"
  },
  "dental_instances": [
    {
      "instance_id": 1,
      "category": "tooth",
      "bbox": [451.5, 333.8, 561.6, 466.3],
      "score": 1.0,
      "fdi": "81",
      "fdi_candidates": ["81", "41"],
      "arch": "lower",
      "arch_position": 6,
      "review_status": "pending_professional_review",
      "mask_thumbnail_b64": "<base64-png-string>"
    }
  ],
  "detections": [
    {
      "detection_id": 1,
      "label": "caries",
      "label_es": "Posibles signos de caries",
      "score": 0.72,
      "bbox": [120.0, 200.0, 180.0, 260.0],
      "associated_tooth_instance_id": 3,
      "association_type": "assigned",
      "source": "dentadetect"
    }
  ],
  "lesion_findings": [
    {
      "finding_id": 1,
      "source": "unet",
      "lesion_class": null,
      "bbox_pixels": [100, 150, 200, 250],
      "area_pixels": 1200,
      "associated_tooth_instance_id": null,
      "association_type": "soft_tissue_finding",
      "tooth_candidates": []
    }
  ],
  "spatial_associations": [
    {
      "tooth_instance_id": 3,
      "detection_ids": [1],
      "fdi_candidates": ["71", "31"]
    }
  ],
  "fdi_summary": {
    "total_teeth": 7,
    "assigned": 6,
    "ambiguous": 1,
    "unassigned": 0,
    "dentition": "mixed"
  },
  "depth_available": true,
  "partial_result": false,
  "errors": {},
  "model_versions": {
    "dentatoothseg": "iop-v2-imagenet",
    "dentadetect": "pretrained-premium",
    "dentaquality": "quality-v1-imagenet",
    "dentadepth": "depth-anything-v2-small"
  },
  "analysis_limitations": [
    "No clinical or pediatric validation performed",
    "Results require professional review before any clinical use",
    "Models trained on adult dentition (IOP-Compass). Pediatric generalization not validated.",
    "DentaLesionSeg disabled (unverified dataset license)"
  ],
  "professional_review_required": true
}
```

---

## FDI Candidates

Each `dental_instances[n]` has:
```json
"fdi": "81",                    // top candidate (display as suggestion)
"fdi_candidates": ["81", "41"], // all candidates ranked by confidence
"arch": "lower",
"arch_position": 6,
"review_status": "pending_professional_review"
```

**UI rule**: Never display a single FDI as confirmed. Show candidates ranked with confidence. The professional selects or corrects the final FDI.

---

## Quality States

```
quality.quality_status:
  "accepted"  - rules and NN agree: image is usable
  "rejected"  - rules and/or NN reject the image
  "uncertain" - rules and NN disagree

quality.quality_disagreement: true when rules != NN result
```

**In `deployment` mode**: if `quality_status == "rejected"`, the response may still include partial analysis but show a prominent quality warning.
**In `experimental` mode**: analysis always continues; show quality warning regardless.

Recommended UX: show a "Retake photo" prompt if `quality_status == "rejected"` and `analysis_mode == "deployment"`.

---

## Masks

```json
dental_instances[n].mask_thumbnail_b64  // base64 PNG, max 256px thumbnail, or null
```

Decode with `atob()` on client. Display as a semi-transparent overlay on the original image.
**Never display masks as clinical ground truth.** They are model predictions pending review.

---

## Partial Results

```json
"partial_result": true            // one or more modules failed
"errors": {
  "dentatoothseg": "CUDA OOM",   // per-module error message
  "dentafdi": "No teeth found"
}
```

Show a warning banner when `partial_result == true`. Allow the professional to still view whatever succeeded.

---

## Professional Review Workflow

```
1. POST /v1/analyze → PipelineResult (all findings = pending_professional_review)
2. Display findings to dental professional
3. Professional confirms/corrects FDI, accepts/rejects detections
4. Your backend stores confirmed findings (DentaGrowth only accepts confirmed data)
5. Never auto-confirm anything from ML output
```

`professional_review_required` is **always `true`**. Never skip this step.

---

## Error Codes

| HTTP | Meaning | Action |
|---|---|---|
| 200 | Success (may include `partial_result: true`) | Render result |
| 400 | Invalid/corrupt image | Show "Invalid image" error |
| 401 | Invalid API key | Server config error (never show to user) |
| 413 | Image too large (>20MB) | Show "Image too large, max 20MB" |
| 422 | Malformed `request_data` JSON | Fix client-side JSON |
| 503 | Models still loading | Retry after 5s, up to 180s |
| 500 | Unexpected error (body may have partial result) | Log, show generic error |

---

## Timeouts

| Scenario | Recommended timeout |
|---|---|
| Cold start (first request) | 180s |
| Warm inference (512px) | 30s |
| Warm inference (1024px) | 60s |
| Health checks | 5s |

---

## Next.js Integration Example

```typescript
// app/api/analyze/route.ts
import { NextRequest, NextResponse } from 'next/server'

export async function POST(req: NextRequest) {
  // 1. Forward the multipart form from the browser to the ML service
  const formData = await req.formData()

  // 2. Add analysis parameters
  const requestData = JSON.stringify({
    age: Number(formData.get('age')) || undefined,
    image_id: formData.get('imageId') as string || undefined,
    visit_id: formData.get('visitId') as string || undefined,
    analysis_mode: 'experimental',
  })
  formData.set('request_data', requestData)

  // 3. Call ML service from server (key never exposed to browser)
  const mlResponse = await fetch(`${process.env.DENTAIA_ML_URL}/v1/analyze`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${process.env.DENTAIA_API_KEY}` },
    body: formData,
    signal: AbortSignal.timeout(30_000),
  })

  if (!mlResponse.ok) {
    const err = await mlResponse.text()
    return NextResponse.json({ error: 'ML service error', detail: err },
                             { status: mlResponse.status })
  }

  const result = await mlResponse.json()
  return NextResponse.json(result)
}
```

```typescript
// lib/dentaia.ts - type definitions
export interface FdiCandidate { fdi: string; confidence?: number; dentition: string }
export interface DentalInstance {
  instance_id: number; bbox: number[]; score: number
  fdi: string; fdi_candidates: string[]; arch: string
  review_status: 'pending_professional_review'
  mask_thumbnail_b64: string | null
}
export interface AnalyzeResponse {
  schema_version: string; run_id: string; image_id?: string
  analysis_status: 'complete' | 'partial' | 'quality_rejected' | 'error'
  quality: { quality_status: 'accepted' | 'rejected' | 'uncertain'; quality_disagreement: boolean }
  dental_instances: DentalInstance[]
  detections: Array<{ label: string; score: number; bbox: number[]; associated_tooth_instance_id?: number }>
  lesion_findings: Array<{ source: string; lesion_class: string | null; association_type: string }>
  partial_result: boolean; errors: Record<string, string>
  model_versions: Record<string, string>
  analysis_limitations: string[]
  professional_review_required: true
  processing_time_ms: Record<string, number>
}
```

---

## Environment Variables (Next.js .env.local)

```bash
DENTAIA_ML_URL=http://localhost:8000     # ML service URL (server-side only)
DENTAIA_API_KEY=your-secret-key-here    # Never prefix with NEXT_PUBLIC_
```

---

## Clinical Limitations (always display to user)

The frontend must display these on every analysis result:
- No pediatric or clinical validation has been performed
- All results require review by a licensed dental professional before any clinical use
- Models were trained on adult dentition; pediatric generalization is not validated
- This is not a certified medical device

---

## Odontogram Integration

FDI mapping for odontogram UI:
- Quadrant 1 (upper right, permanent): 11-18
- Quadrant 2 (upper left, permanent): 21-28
- Quadrant 3 (lower left, permanent): 31-38
- Quadrant 4 (lower right, permanent): 41-48
- Quadrant 5 (upper right, deciduous): 51-55
- Quadrant 6 (upper left, deciduous): 61-65
- Quadrant 7 (lower left, deciduous): 71-75
- Quadrant 8 (lower right, deciduous): 81-85

Each `dental_instances[n].fdi_candidates` maps to odontogram slots.
Highlight candidates; let professional confirm the final assignment.
Ambiguous teeth (`fdi == null`) should show a "?" on the odontogram.

---

## LesionSeg — Experimental Profile

DentaLesionSeg (U-Net binary lesion segmentation) is **disabled by default** in the deployment profile due to an unverified training dataset license. It is available in the academic experimental profile only.

**To enable (local/academic use only):**
```
DENTAIA_ENABLE_LESIONSEG=1
DENTAIA_PROFILE=experimental
```
Or use `.env.experimental` (included in the ML repo).

**When enabled, `lesion_findings` contains U-Net candidate regions:**
```json
"lesion_findings": [
  {
    "finding_id": 1,
    "source": "unet",
    "lesion_class": null,
    "bbox_pixels": [100, 150, 200, 250],
    "area_pixels": 1200,
    "associated_tooth_instance_id": 2,
    "association_type": "assigned",
    "tooth_candidates": [{"tooth_instance_id": 2, "iou": 0.12, "containment": 0.65}]
  }
]
```

| Field | Notes |
|---|---|
| `source` | Always `"unet"` for U-Net regions; `"rfdetr"` for DentaDetect detections |
| `lesion_class` | Always `null` — U-Net is binary (lesion/no-lesion), no class label |
| `association_type` | `"assigned"`, `"ambiguous"`, `"soft_tissue_finding"`, `"unassigned"`, `"not_applicable"` |
| `tooth_candidates` | All candidate teeth with iou + containment scores |

**UI rule**: U-Net findings have no class — do NOT display as "caries" or any specific diagnosis. Display as "candidate region for review." Only RF-DETR detections carry class labels.

**License status**: Dataset provenance unverified. For academic local use only. Do NOT use in production or shared deployments without verifying the dataset license.

---

## References

- Full API reference: `docs/API_INTEGRATION.md`
- OpenAPI schema: `docs/openapi.json`
- Deployment procedure: `docs/DEPLOYMENT_PROCEDURE.md`
