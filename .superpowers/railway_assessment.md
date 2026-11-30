# Railway Viability Assessment — DentaIA Kids ML
Generated: 2026-11-29

## Service requirements (measured)
- Docker image: 2.63 GB (CPU PyTorch)
- RAM at load: ~716 MiB
- RAM during inference: ~832 MiB
- Cold start: ~35s (local Docker with volume mount)
- Weights volume: ~700 MB (ToothSeg 334MB + Quality 17MB + Detect 122MB + Depth 95MB)
- Warm latency: ~1.2s per 512px request (CPU)

## Railway assessment

### RAM
Hobby plan: 8 GB RAM limit per service.
Measured usage: 832 MiB peak. **VIABLE** — well within limits.

### Image size
Railway pulls from Docker Hub or GitHub Container Registry.
Image: 2.63 GB (CPU PyTorch). Railway has no documented image size limit for Hobby/Pro.
Pull time on first deploy: 3-5 min depending on upstream bandwidth.
**VIABLE** — but initial deploy is slow.

### Weights provisioning
Railway offers persistent volumes (Hobby: up to 50 GB; Pro: up to 500 GB).
Weights (~700 MB) fit easily. Strategy:
1. Build image WITHOUT weights (already done — Dockerfile excludes them)
2. Create Railway volume, mount at /weights
3. On first deploy, copy weights to volume via Railway shell or a one-time init container
**VIABLE** — but requires manual weight provisioning step (no automated secret weight delivery).
Railway does not support S3 mounts natively; weights must be copied into the volume.

### Cold start
Hobby plan: services stay running (no sleep). Cold start only on first deploy or redeploy.
~35s model load is acceptable for initial startup; subsequent requests hit warm models.
Free plan: sleeps after inactivity → NOT viable for this service.
**VIABLE on Hobby plan** ($5/mo).

### GPU
Railway does not offer GPU instances on any standard plan (confirmed as of late 2025).
CPU-only inference at ~1.2s/request is acceptable for a prototype.
**NO GPU available on Railway.**

### Healthcheck
Railway supports HTTP healthchecks. Our /health/live (no auth) works perfectly.
Set healthcheck path: /health/live, start period: 120s.
**VIABLE.**

### Recommended plan
Railway Hobby ($5/mo): always-on, 8 GB RAM, 50 GB volume. Sufficient for prototype.
Railway Pro ($20/mo): higher limits, priority support. Not needed initially.

## VERDICT: VIABLE — with conditions

Conditions:
1. Use Hobby plan (not Free — Free plan sleeps services)
2. Manual weight provisioning to Railway volume on first deploy
3. CPU-only inference (~1.2s/req); GPU upgrade requires migrating to a different platform
4. Weights with CC BY-NC-SA license must remain private (Railway volumes are private) ✓

## Alternative platforms (if Railway not preferred)

| Platform | RAM | GPU | Volume | Cold start | Price | Notes |
|---|---|---|---|---|---|---|
| **Railway Hobby** | 8 GB | No | 50 GB | No sleep | $5/mo | Recommended for prototype |
| **Fly.io** | Up to 8 GB | No (standard) | Persistent volumes | Low | ~$6/mo | Good Docker support, persistent volumes, global regions |
| **Render** | Up to 8 GB | No | Persistent disks | 30-60s on free | $7/mo | Similar to Railway, slightly simpler UI |
| **Hetzner VPS (CX32)** | 8 GB | No | 80 GB | N/A | €5.4/mo | Full control, lowest cost, SSH required |
| **DigitalOcean Droplet** | 8 GB | No | Block storage | N/A | $48/mo | More expensive, full control |
| **AWS EC2 g4dn.xlarge** | 16 GB | T4 GPU | EBS | N/A | ~$0.53/hr | GPU inference, overkill for prototype |
| **Hetzner GPU (GX2-120)** | 120 GB | A100 | Storage | N/A | €7.37/hr | Full GPU, expensive |

**Recommendation**: Railway Hobby for prototype. Hetzner CX32 or Fly.io for cost-conscious production.
For GPU inference: migrate Dockerfile to CUDA variant and use Hetzner GX2 or AWS g4dn.
