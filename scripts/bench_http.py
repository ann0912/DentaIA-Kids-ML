"""Benchmark: 5 consecutive warm HTTP inference requests against the running API."""
import io, json, time, sys
import httpx
import numpy as np
from PIL import Image

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8002"
API_KEY = "bench-key"
REQUIRED_KEYS = {"dental_instances", "quality", "model_versions", "analysis_status",
                 "professional_review_required", "schema_version"}

def make_synthetic_png(size=512) -> bytes:
    arr = np.random.randint(100, 200, (size, size, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def run_request(png_bytes: bytes, idx: int) -> dict:
    t0 = time.perf_counter()
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{BASE_URL}/v1/analyze",
            headers={"Authorization": f"Bearer {API_KEY}"},
            files={"image": ("test.png", png_bytes, "image/png")},
            data={"request_data": json.dumps({"age": 8, "image_id": f"bench-{idx}",
                                               "analysis_mode": "experimental"})},
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {"status": resp.status_code, "elapsed_ms": round(elapsed_ms, 1),
            "body": resp.json() if resp.status_code == 200 else resp.text}

png = make_synthetic_png(512)
latencies = []
all_ok = True

print(f"Benchmarking {BASE_URL} — 5 warm requests at 512×512")
for i in range(5):
    r = run_request(png, i)
    latencies.append(r["elapsed_ms"])
    if r["status"] != 200:
        print(f"  [{i+1}] HTTP {r['status']} — FAIL: {r['body'][:200]}")
        all_ok = False
        continue
    body = r["body"]
    missing = REQUIRED_KEYS - set(body.keys())
    if missing:
        print(f"  [{i+1}] MISSING KEYS: {missing}")
        all_ok = False
    else:
        teeth = len(body.get("dental_instances", []))
        pr = body.get("professional_review_required", False)
        partial = body.get("partial_result", False)
        status = body.get("analysis_status", "?")
        print(f"  [{i+1}] {r['elapsed_ms']}ms | status={status} | teeth={teeth} | partial={partial} | prof_review={pr}")

avg = round(sum(latencies) / len(latencies), 1)
print(f"\nLatencies: {latencies}")
print(f"Avg: {avg}ms | Min: {min(latencies)}ms | Max: {max(latencies)}ms")
print(f"All contract checks: {'PASS' if all_ok else 'FAIL'}")
