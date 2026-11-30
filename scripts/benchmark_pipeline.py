"""DentaIA Kids — pipeline performance benchmark.

Measures:
  - Cold-load time (model loading)
  - Per-module latency (warm)
  - Total end-to-end latency
  - Peak VRAM (CUDA)
  - RAM usage
  - Behavior at 256x256, 512x512, 1024x1024
  - Invalid input handling

Usage:
    .venv\Scripts\python.exe -B scripts/benchmark_pipeline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _vram_mib() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return 0.0


def _ram_mib() -> float:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except ImportError:
        return -1.0


def _run_once(pipeline, image: np.ndarray, label: str) -> dict:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = pipeline.run(image, patient_age=10, include_depth=True)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "label": label,
        "resolution": f"{image.shape[1]}x{image.shape[0]}",
        "total_ms": total_ms,
        "per_module_ms": result.processing_time_ms,
        "partial_result": result.partial_result,
        "errors": result.errors,
        "peak_vram_mib": _vram_mib(),
        "ram_mib": _ram_mib(),
        "tooth_count": len(result.tooth_instances),
        "detect_count": len(result.detect_instances),
    }


def main():
    from dentaia_pipeline.pipeline import DentaiaPipeline

    report: dict = {"runs": [], "invalid_inputs": []}

    # --- Cold load ---
    print("Loading pipeline (cold)...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    pipeline = DentaiaPipeline()
    load_ms = round((time.perf_counter() - t_load) * 1000, 1)
    report["cold_load_ms"] = load_ms
    report["cold_load_vram_mib"] = _vram_mib()
    report["cold_load_ram_mib"] = _ram_mib()
    print(f"  load: {load_ms}ms | VRAM: {_vram_mib()} MiB | RAM: {_ram_mib()} MiB")

    # --- Resolutions ---
    for res in [256, 512, 1024]:
        img = np.random.randint(0, 255, (res, res, 3), dtype=np.uint8)
        # warmup at 512
        if res == 512:
            print(f"  warmup at {res}x{res}...", flush=True)
            pipeline.run(img, patient_age=10, include_depth=False)

        # measure 2 runs, report average
        runs = []
        for i in range(2):
            label = f"{res}x{res}_run{i+1}"
            print(f"  measuring {label}...", flush=True)
            r = _run_once(pipeline, img, label)
            print(f"    total={r['total_ms']}ms VRAM={r['peak_vram_mib']}MiB partial={r['partial_result']}")
            runs.append(r)
        report["runs"].extend(runs)

    # --- Invalid input handling ---
    invalid_cases = [
        ("none_input", None),
        ("wrong_ndim", np.zeros((64, 64), dtype=np.uint8)),
        ("wrong_channels", np.zeros((64, 64, 1), dtype=np.uint8)),
        ("too_small", np.zeros((4, 4, 3), dtype=np.uint8)),
    ]
    for label, bad_input in invalid_cases:
        try:
            pipeline.run(bad_input, patient_age=10)
            report["invalid_inputs"].append({"case": label, "raised": False, "error": None})
            print(f"  invalid [{label}]: no exception raised (unexpected)")
        except (ValueError, TypeError, AttributeError) as e:
            report["invalid_inputs"].append({"case": label, "raised": True, "error": str(e)[:100]})
            print(f"  invalid [{label}]: correctly raised {type(e).__name__}")
        except Exception as e:
            report["invalid_inputs"].append({"case": label, "raised": True, "error": f"{type(e).__name__}: {e}"[:100]})
            print(f"  invalid [{label}]: raised {type(e).__name__}")

    # --- Save ---
    out_path = Path("runs/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nBenchmark complete — results → {out_path}")

    # Summary
    warm_runs = [r for r in report["runs"] if "512" in r["label"]]
    if warm_runs:
        avg_ms = round(sum(r["total_ms"] for r in warm_runs) / len(warm_runs), 1)
        max_vram = max(r["peak_vram_mib"] for r in warm_runs)
        print(f"  512x512 avg total: {avg_ms}ms | peak VRAM: {max_vram} MiB")


if __name__ == "__main__":
    main()
