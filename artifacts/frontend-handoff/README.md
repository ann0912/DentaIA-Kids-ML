# DentaIA Kids ML — Frontend Integration Package

Generated: 2026-11-29

## Contents

| File | Purpose |
|---|---|
| `FRONTEND_HANDOFF.md` | Quick reference for Next.js integration |
| `API_INTEGRATION.md` | Full API documentation with all endpoint details |
| `openapi.json` | OpenAPI 3.x schema (import into Postman or generate TypeScript client) |
| `DEPLOYMENT_PROCEDURE.md` | How to deploy the ML service remotely |
| `example_response.json` | Anonymized real inference response from the ML service |

## Service status

- 7 modules operational (5 neural + 2 rules)
- 144 tests passing
- Docker CPU image: 2.63GB, cold start ~45s, warm inference ~1.1s (5 modules) / ~1.6s (with LesionSeg)
- Deployment profile: LesionSeg disabled (DENTAIA_ENABLE_LESIONSEG=0)
- Experimental profile: all 5 neural modules enabled (DENTAIA_ENABLE_LESIONSEG=1)

## Active modules (deployment profile)

| Module | Status | Notes |
|---|---|---|
| DentaToothSeg | operational | Mask R-CNN, real weights |
| DentaQuality | operational | Rules + MobileNetV3 NN |
| DentaDetect | operational | RF-DETR Small, 6 dental classes |
| DentaDepth | operational | Relative depth only, not metric |
| DentaFDI Kids | operational | Rules-based |
| DentaGrowth | operational | Confirmed findings only |
| DentaLesionSeg | disabled (deployment) | Enabled in experimental profile only |

## License note

- LesionSeg: experimental local use only — training dataset license unverified
- ToothSeg and Quality: CC BY-NC-SA 4.0 — non-commercial use with citation required
- DentaDetect and DentaDepth: Apache 2.0 — commercial use permitted

## NOT included in this package

Checkpoints, datasets, clinical images, secrets, .env files, training artifacts.

## Important

All ML results require professional review. Never auto-confirm findings.
`professional_review_required` is always `true` in every response.
