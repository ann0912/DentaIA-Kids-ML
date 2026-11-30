# DentaIA Kids ML — API Integration Guide

**Version**: 1.0 · **Updated**: 2026-11-29 · **For**: Next.js / frontend team

---

## Overview

The DentaIA Kids ML API exposes a single analysis endpoint that accepts an intraoral radiograph (JPEG/PNG) and returns structured dental findings. All calls are **server-to-server only** — the API key must never be sent from a browser.

Base URL: `http://<host>:8000` (configure via env var in your backend)

---

## Authentication

Every protected endpoint requires a Bearer token in the `Authorization` header:

```
Authorization: Bearer <DENTAIA_API_KEY>
```

The key is configured via `DENTAIA_API_KEY` environment variable on the API server. Store it in your backend's secret manager and inject it at request time — never expose it to the browser or embed it in client-side code.

---

## Endpoints

### `GET /health/live`

Kubernetes/Docker liveness probe. Returns `200 {"status":"ok"}` immediately (no auth required).

### `GET /health/ready`

Returns `200 {"status":"ready"}` when the pipeline is loaded. Returns `503` while starting up. Use this as a readiness probe.

### `GET /v1/models`

Returns the loaded model list with version metadata. Auth required.

**Response**:
```json
{
  "models": [
    {
      "module": "dentatoothseg",
      "enabled": true,
      "run_id": "iop-v2-imagenet",
      "checkpoint_name": "step-006200.pt",
      "sha256_prefix": "998143dc"
    }
  ]
}
```

### `POST /v1/analyze`

Analyze an intraoral radiograph. Auth required.

**Request** — `multipart/form-data`:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | file | yes | JPEG or PNG, max 20 MB, max 4096×4096 px |
| `request_data` | JSON string | yes | See below |

**`request_data` fields**:
```json
{
  "age": 8,
  "image_id": "patient-100-visit-1",
  "visit_id": "visit-2026-001",
  "request_id": "req-uuid-here",
  "intraoral_view": "periapical",
  "orientation": "bitewing",
  "analysis_mode": "experimental",
  "include_depth": true
}
```

All fields are optional except the implicit requirement that the image be provided. `age` defaults to 10 if omitted.

**Response** (200):
```json
{
  "schema_version": "1.0",
  "run_id": "uuid",
  "image_id": "patient-100-visit-1",
  "analysis_status": "complete",
  "processing_time_ms": { "total": 2540, "dentatoothseg": 604 },
  "quality": {
    "quality_status": "accepted",
    "acceptance_probability": 0.89,
    "rejection_probability": 0.03,
    "quality_disagreement": false,
    "flags": []
  },
  "dental_instances": [
    {
      "instance_id": 0,
      "bbox": [120, 80, 240, 180],
      "confidence": 0.91,
      "mask_png_b64": "<base64 PNG thumbnail>",
      "fdi_number": 11,
      "arch": "upper",
      "position_index": 0
    }
  ],
  "detections": [
    {
      "detection_id": 0,
      "class_name": "caries",
      "confidence": 0.78,
      "bbox": [130, 90, 200, 150]
    }
  ],
  "lesion_findings": [],
  "spatial_associations": [
    {
      "detection_id": 0,
      "tooth_instance_id": 2,
      "fdi_number": 36,
      "iou": 0.42,
      "containment_ratio": 0.71
    }
  ],
  "fdi_summary": {
    "11": { "detections": ["caries"], "lesions": [] }
  },
  "depth_available": true,
  "partial_result": false,
  "errors": {},
  "model_versions": [...],
  "analysis_limitations": [
    "No clinical or pediatric validation performed.",
    "Professional review required before any clinical use.",
    "Models trained on adult dentition only."
  ],
  "professional_review_required": true
}
```

**Error responses**:

| Status | Meaning |
|--------|---------|
| 400 | Corrupt or unreadable image |
| 401 | Missing or wrong API key |
| 413 | Image exceeds 20 MB |
| 415 | Unsupported content-type (not image/jpeg or image/png) |
| 422 | Malformed request_data JSON or image dimensions out of range |
| 500 | Internal server error (safe generic message, details in server logs) |
| 503 | Pipeline not ready yet |

---

## Next.js Integration Example

Create a server-side API route so the key never reaches the browser:

```typescript
// app/api/dental-analyze/route.ts
import { NextRequest, NextResponse } from 'next/server'

const DENTAIA_URL = process.env.DENTAIA_API_URL!      // e.g. http://dentaia-service:8000
const DENTAIA_KEY = process.env.DENTAIA_API_KEY!      // server-side only, not NEXT_PUBLIC_

export async function POST(req: NextRequest) {
  const form = await req.formData()
  const imageFile = form.get('image') as File | null
  const patientAge = form.get('age') as string | null

  if (!imageFile) {
    return NextResponse.json({ error: 'image required' }, { status: 400 })
  }

  // Forward to DentaIA
  const upstream = new FormData()
  upstream.append('image', imageFile)
  upstream.append('request_data', JSON.stringify({
    age: patientAge ? parseInt(patientAge) : 10,
    image_id: crypto.randomUUID(),
    analysis_mode: 'experimental',
  }))

  const resp = await fetch(`${DENTAIA_URL}/v1/analyze`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${DENTAIA_KEY}` },
    body: upstream,
  })

  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}))
    return NextResponse.json(err, { status: resp.status })
  }

  const result = await resp.json()
  return NextResponse.json(result)
}
```

**`.env.local`** (never commit):
```
DENTAIA_API_URL=http://localhost:8000
DENTAIA_API_KEY=your-secret-key
```

---

## `analysis_status` values

| Value | Meaning |
|-------|---------|
| `complete` | All enabled modules ran successfully |
| `partial` | One or more modules failed; `errors` lists them; `partial_result: true` |
| `quality_rejected` | Image quality too low; dental analysis not performed |
| `error` | Fatal pipeline error |

---

## Limitations (must display to users)

The API always returns `professional_review_required: true` and populates `analysis_limitations`. Your UI **must** display these to any clinical user before showing results. The limitations currently are:

1. No clinical or pediatric validation performed.
2. Professional review required before any clinical use.
3. Models trained on adult dentition only — pediatric findings are exploratory.

---

## Docker run command (reference)

```bash
docker run --rm \
  -p 8000:8000 \
  -e DENTAIA_API_KEY=your-secret-key \
  -e DENTAIA_RUNS_DIR=/weights/runs \
  -e DENTAIA_ENABLE_LESIONSEG=0 \
  -e DENTAIA_ENABLE_DEPTH=1 \
  -v /path/to/DentaIA-runs:/weights/runs \
  dentaia-kids-api:latest
```

GPU variant — requires CUDA 12.6 driver and nvidia-container-toolkit:
```bash
docker run --rm --gpus all \
  -p 8000:8000 \
  -e DENTAIA_API_KEY=your-secret-key \
  -e DENTAIA_RUNS_DIR=/weights/runs \
  -v /path/to/DentaIA-runs:/weights/runs \
  dentaia-kids-api:latest
```

Build GPU image:
```bash
docker build \
  --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04 \
  --build-arg TORCH_VARIANT=cu126 \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 \
  --tag dentaia-kids-api:latest .
```

---

## Health check integration (Kubernetes)

```yaml
livenessProbe:
  httpGet:
    path: /health/live
    port: 8000
  initialDelaySeconds: 5
  periodSeconds: 10

readinessProbe:
  httpGet:
    path: /health/ready
    port: 8000
  initialDelaySeconds: 30
  periodSeconds: 5
  failureThreshold: 24   # 2 min startup window
```

---

## Security notes

- The API key is never logged, never returned in responses, and compared with `secrets.compare_digest` (timing-safe).
- Image bytes are never logged or sent to third parties.
- Absolute filesystem paths are never exposed in responses.
- DentaLesionSeg is disabled by default (`DENTAIA_ENABLE_LESIONSEG=0`). Enable only after license verification.
