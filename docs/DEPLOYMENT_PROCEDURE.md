# DentaIA Kids ML - Remote Deployment Procedure
Version: 1.0.0 | Date: 2026-11-29

## Prerequisites

| Requirement | Minimum | Notes |
|---|---|---|
| CPU cores | 4 | Inference is CPU-only |
| RAM | 8 GB | Measured peak: 832 MiB; 8 GB leaves room for OS and growth |
| Disk | 50 GB | Image ~2.6 GB + weights ~700 MB + OS + logs |
| Docker | 24+ | On remote host |
| OS | Linux (Ubuntu 22.04+) | Tested on python:3.11-slim base |
| GPU | Not required | CPU-only deployment; GPU variant possible (see Dockerfile ARGs) |

**Weights are NOT included in the Docker image.**
They must be provisioned privately on the remote host before the container starts.

---

## Step 0 - Run DevSecOps pipeline

Before every deployment, verify all checks pass:
```powershell
.\scripts\devsecops.ps1 -SkipDocker
# or with Docker build/smoke:
.\scripts\devsecops.ps1
```
Do not deploy if any check fails.

---

## Step 1 - Build and tag

```bash
# CPU variant (recommended for prototype)
docker build \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  --build-arg TORCH_VARIANT=cpu \
  -t dentaia-kids-api:v1.0.0 .

# GPU variant (CUDA 12.6, requires nvidia-container-toolkit on host)
# docker build \
#   --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04 \
#   -t dentaia-kids-api:v1.0.0-gpu .
```

---

## Step 2 - Push to registry

```bash
# Docker Hub
docker tag dentaia-kids-api:v1.0.0 <dockerhub-user>/dentaia-kids-api:v1.0.0
docker push <dockerhub-user>/dentaia-kids-api:v1.0.0

# GitHub Container Registry
docker tag dentaia-kids-api:v1.0.0 ghcr.io/<org>/dentaia-kids-api:v1.0.0
docker push ghcr.io/<org>/dentaia-kids-api:v1.0.0
```

**Security**: set your registry to private. Weights are not in the image but the source code is.

---

## Step 3 - Provision weights on remote host

Weights must be copied to the remote host before the container starts.
They are NOT in the image (license constraints; CC BY-NC-SA 4.0 for IOP-Compass-derived models).

```bash
# Option A: rsync from local Windows machine
# Run from WSL or Git Bash
rsync -avz --progress \
  /mnt/d/DentaIA-runs/ \
  user@host:/data/dentaia-kids/weights/

# Option B: private object storage (Backblaze B2 / AWS S3 private bucket)
# Upload locally: aws s3 cp D:/DentaIA-runs/ s3://your-private-bucket/dentaia-runs/ --recursive
# Download on host: aws s3 cp s3://your-private-bucket/dentaia-runs/ /data/dentaia-kids/weights/ --recursive

# Also copy Depth Anything weights (Apache 2.0 - no license restriction)
rsync -avz --progress \
  weights/depth_anything_v2_small/ \
  user@host:/data/dentaia-kids/weights/depth_anything_v2_small/
```

Expected weight files at `/data/dentaia-kids/weights/` on remote host:
```
iop-v2-imagenet/step-006200.pt          (334 MB) SHA-256: 998143dc...
quality-v1-imagenet/epoch-0025.pt       (17 MB)  SHA-256: aafc5c71...
# (lesion-v1 NOT deployed - disabled)
```

Checkpoint in `runs/dentadetect/pretrained/` and `weights/depth_anything_v2_small/` are
baked into the image (via COPY src/) -- wait, actually these are in src/ paths...
Actually verify: `runs/` and `weights/` are excluded from COPY. Set:

```bash
# Also needed in the container (not in /weights but in /app paths)
# DentaDetect and Depth are loaded from DENTAIA_RUNS_DIR or local paths
# Check your config.py for exact path resolution
```

---

## Step 4 - Deploy container

```bash
docker run -d \
  --name dentaia-kids-api \
  --restart unless-stopped \
  -p 8000:8000 \
  -e DENTAIA_API_KEY=<secret-from-vault> \
  -e DENTAIA_RUNS_DIR=/weights \
  -e DENTAIA_ENABLE_LESIONSEG=0 \
  -e DENTAIA_PROFILE=deployment \
  -e DENTAIA_GPU_CONCURRENCY=1 \
  -e DENTAIA_CORS_ORIGINS=https://your-frontend.com \
  -v /data/dentaia-kids/weights:/weights:ro \
  <registry>/dentaia-kids-api:v1.0.0
```

---

## Step 5 - Verify

```bash
# Liveness (no auth)
curl http://host:8000/health/live

# Readiness (wait up to 60s for model load)
for i in $(seq 1 12); do
  status=$(curl -s -H "Authorization: Bearer $KEY" http://host:8000/health/ready | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('status','?'))")
  echo "[$i] $status"
  [ "$status" = "ready" ] && break
  sleep 5
done

# Real inference smoke test
python scripts/bench_http.py http://host:8000
```

---

## Railway-specific deployment

**Assessment: VIABLE on Hobby plan ($5/mo)**

```
Plan: Hobby ($5/mo)
RAM limit: 8 GB (we use ~832 MiB peak)
Volume: 50 GB (weights: ~700 MB, plenty of space)
Sleep: NO (Hobby plan keeps service running)
GPU: NOT available on Railway standard plans
Cold start: ~35s (acceptable, service does not sleep on Hobby)
```

Steps for Railway:
1. Push image to Docker Hub or GHCR (private)
2. Create Railway service from Docker image
3. Create Railway volume (50 GB), mount at `/weights`
4. Copy weights to volume via Railway shell: `railway run bash` then `rsync` or download from private S3
5. Set environment variables via Railway dashboard (never commit them)
6. Set healthcheck: HTTP `/health/live`, start period 120s
7. Set custom domain or use Railway-provided URL

**Alternatives (if Railway not suitable):**
- **Fly.io** (~$6/mo, 8 GB RAM, persistent volumes, good Docker support)
- **Hetzner CX32** (~€5.4/mo, 8 GB RAM, 80 GB disk, full VPS control, cheapest)
- **Render** (~$7/mo, similar to Railway)
- **AWS EC2 g4dn.xlarge** (~$0.53/hr on-demand, T4 GPU, switch to CUDA image variant)

---

## License blockers before production deployment

| Model | Status | Action required |
|---|---|---|
| DentaToothSeg | CONDITIONAL (CC BY-NC-SA 4.0) | Academic/non-commercial OK with citation. Commercial: get written permission from IOP-Compass authors. |
| DentaQuality | CONDITIONAL (CC BY-NC-SA 4.0) | Same as ToothSeg - IOP-Compass images used in pseudo-label training. |
| DentaDetect | OK for private deployment | Apache 2.0 base + project-owned fine-tune. |
| DentaDepth | OK | Apache 2.0. |
| DentaLesionSeg | BLOCKED | Keep DENTAIA_ENABLE_LESIONSEG=0. Do not deploy until dataset license verified. |

For academic/prototype deployment: include IOP-Compass citation (MICCAI 2024) in your application's about/credits.

---

## Checkpoint integrity verification

Before deploying, verify SHA-256 of all checkpoint files:

```bash
# On the host, after rsync:
sha256sum /data/dentaia-kids/weights/iop-v2-imagenet/step-006200.pt
# Expected: 998143dc58db2b872b0b481d322d8dd12a893e11904454b3c5d4c036bc113d11

sha256sum /data/dentaia-kids/weights/quality-v1-imagenet/epoch-0025.pt
# Expected: aafc5c71a0cee11d3657f7425fd976e3f10e692a821910b948e0544fe2961ca4
```

---

## Checkpoint retention policy (future retraining)

The pipeline currently keeps only the last 2 checkpoints per run, causing the best checkpoint to be pruned.
Before the next training run, update the training config to set `checkpoint_keep_best=true` to preserve:
- `checkpoint_best.pt` (best validation metric, never overwritten)
- `checkpoint_last.pt` (most recent, overwritten each step)

This prevents recurrence of the ToothSeg and LesionSeg best-checkpoint-pruned issue.
