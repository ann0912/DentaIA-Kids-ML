"""DentaIA API — environment-driven configuration."""
import os

DENTAIA_RUNS_DIR = os.getenv("DENTAIA_RUNS_DIR", "D:/DentaIA-runs")
API_SECRET_KEY = os.getenv("DENTAIA_API_KEY", "")
MAX_IMAGE_BYTES = int(os.getenv("DENTAIA_MAX_IMAGE_BYTES", str(20 * 1024 * 1024)))
MAX_IMAGE_DIM = int(os.getenv("DENTAIA_MAX_IMAGE_DIM", "4096"))
ENABLE_LESIONSEG = os.getenv("DENTAIA_ENABLE_LESIONSEG", "0") == "1"
ENABLE_DEPTH = os.getenv("DENTAIA_ENABLE_DEPTH", "1") == "1"
DEPLOYMENT_PROFILE = os.getenv("DENTAIA_PROFILE", "deployment")
GPU_CONCURRENCY_LIMIT = int(os.getenv("DENTAIA_GPU_CONCURRENCY", "1"))
CORS_ORIGINS = (
    [o for o in os.getenv("DENTAIA_CORS_ORIGINS", "").split(",") if o]
    if os.getenv("DENTAIA_CORS_ORIGINS") else []
)
