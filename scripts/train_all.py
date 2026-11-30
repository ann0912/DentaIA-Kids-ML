"""DentaIA Kids — central training orchestrator.

Runs eligible training/evaluation jobs sequentially, one GPU process at a time.
Skips blocked modules and already-completed runs.

Usage:
    .venv\Scripts\python.exe -B scripts/train_all.py [--dry-run] [--module NAME]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import tomllib

PIPELINE_CONFIG = Path("configs/training_pipeline.toml")
VENV_PYTHON = Path(".venv/Scripts/python.exe")
RESULTS_FILE = Path("runs/train_all_results.json")


def _load_pipeline() -> dict:
    return tomllib.loads(PIPELINE_CONFIG.read_text(encoding="utf-8"))


def _vram_available_mib() -> float:
    """Return available GPU VRAM in MiB, 0 if unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.init()
            free, total = torch.cuda.mem_get_info(0)
            return free / 2**20
    except Exception:
        pass
    return 0.0


def _run_id_from_config(config_path: str) -> str | None:
    try:
        cfg = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
        return cfg.get("run_id")
    except Exception:
        return None


def _is_completed(config_path: str, runs_dir: str) -> tuple[bool, str | None]:
    """Return (completed, checkpoint_path_or_None)."""
    if not config_path:
        return False, None
    run_id = _run_id_from_config(config_path)
    if not run_id:
        return False, None
    run_dir = Path(runs_dir) / run_id
    results = run_dir / "results.json"
    if results.exists():
        try:
            data = json.loads(results.read_text())
            if data.get("steps", 0) > 0:
                return True, None
        except Exception:
            pass
    # Find latest checkpoint for resume
    checkpoints = sorted(run_dir.glob("step-*.pt"), reverse=True)
    latest = str(checkpoints[0]) if checkpoints else None
    return False, latest


def _verify_prerequisites(device: str) -> list[str]:
    """Return list of prerequisite errors (empty = OK)."""
    errors = []
    if device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                errors.append("CUDA device requested but not available")
            else:
                free_mib = _vram_available_mib()
                if free_mib < 512:
                    errors.append(f"Low VRAM: {free_mib:.0f} MiB free (need ≥512 MiB)")
        except ImportError:
            errors.append("torch not importable")
    return errors


def _run_rules_check(module_name: str) -> dict:
    snippets = {
        "dentaquality": (
            "import sys; sys.path.insert(0,'src'); "
            "from dentaquality.assessor import assess_quality; import numpy as np; "
            "r=assess_quality(np.zeros((32,32,3),dtype='uint8')); "
            "assert r.schema_version=='1.0'"
        ),
        "dentafdi": (
            "import sys; sys.path.insert(0,'src'); "
            "from dentafdi.mapper import assign_fdi; "
            "r=assign_fdi(1,[5,5,10,10],100,100,patient_age=8); "
            "assert r.review_status=='pending_professional_review' and r.schema_version=='1.0'"
        ),
        "dentagrowth": (
            "import sys; sys.path.insert(0,'src'); "
            "from dentagrowth.tracker import PatientTimeline,summarize_timeline; "
            "s=summarize_timeline(PatientTimeline(patient_id='p1')); "
            "assert s['schema_version']=='1.0'"
        ),
    }
    snippet = snippets.get(module_name)
    if not snippet:
        return {"status": "skipped", "reason": "no rules check defined"}
    try:
        proc = subprocess.run([str(VENV_PYTHON), "-c", snippet],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=30)
        if proc.returncode != 0:
            return {"status": "failed", "stderr": proc.stderr[:300]}
        return {"status": "ok", "strategy": "rules"}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _run_training(config_path: str, resume_path: str | None, dry_run: bool,
                  device: str) -> dict:
    errors = _verify_prerequisites(device)
    if errors:
        return {"status": "failed", "reason": "; ".join(errors)}

    cmd = [str(VENV_PYTHON), "-B", "scripts/train.py",
           "--experiment", config_path]
    if resume_path:
        cmd += ["--resume", resume_path]

    if dry_run:
        return {"status": "dry_run", "cmd": " ".join(cmd),
                "resume": resume_path}

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        elapsed = round(time.perf_counter() - t0, 1)
        if proc.returncode == 0:
            # Parse printed JSON result
            try:
                result_data = json.loads(proc.stdout)
                return {"status": "ok", "elapsed_seconds": elapsed,
                        "steps": result_data.get("steps", "?"),
                        "peak_allocated_mib": result_data.get(
                            "training_peak_allocated_mib", "?")}
            except Exception:
                return {"status": "ok", "elapsed_seconds": elapsed}
        return {"status": "failed", "returncode": proc.returncode,
                "stderr": proc.stderr[-800:], "elapsed_seconds": elapsed}
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


INFERENCE_SNIPPETS = {
    "dentadetect": (
        "import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); "
        "from dentadetect.pipeline import predict; import numpy as np; "
        "r=predict(np.zeros((64,64,3),dtype='uint8'),image_id='orch',run_id='orch'); "
        "assert r.schema_version=='1.0' and not r.blocked and not r.clinical_validation; "
        "print(f'ok (vram={r.vram_mib:.0f}MiB)')"
    ),
    "dentadepth": (
        "import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); "
        "from dentadepth.estimator import estimate_depth; import numpy as np; "
        "r=estimate_depth(np.zeros((32,32,3),dtype='uint8'),image_id='orch',run_id='orch'); "
        "assert r['schema_version']=='1.0'; "
        "print(f'ok ({r[\"inference_seconds\"]}s vram={r[\"peak_allocated_mib\"]}MiB)')"
    ),
}


def _run_inference_check(module_name: str) -> dict:
    snippet = INFERENCE_SNIPPETS.get(module_name)
    if not snippet:
        return {"status": "skipped", "reason": "no inference check defined"}
    try:
        proc = subprocess.run([str(VENV_PYTHON), "-B", "-c", snippet],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=120)
        if proc.returncode != 0:
            return {"status": "failed", "stderr": proc.stderr[-400:]}
        return {"status": "ok", "strategy": "inference", "output": proc.stdout.strip()}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _run_module(name: str, mod_cfg: dict, pipeline_cfg: dict, dry_run: bool) -> dict:
    strategy   = mod_cfg.get("strategy", "")
    config_path = mod_cfg.get("config", "")
    runs_dir   = pipeline_cfg["pipeline"]["runs_dir"]
    device     = pipeline_cfg["pipeline"].get("device", "cuda")

    if not mod_cfg.get("enabled", False):
        return {"status": "skipped",
                "reason": mod_cfg.get("blocked_reason", "disabled in pipeline config")}

    if strategy == "rules":
        return _run_rules_check(name)

    if strategy in ("checkpoint_eval", "pretrained_inference"):
        return _run_inference_check(name)

    # GPU / training strategies
    completed, resume = _is_completed(config_path, runs_dir)
    if completed:
        return {"status": "skipped", "reason": "already completed and verified"}

    return _run_training(config_path, resume, dry_run, device)


def main():
    parser = argparse.ArgumentParser(description="DentaIA training orchestrator")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--module", help="Run only this module")
    args = parser.parse_args()

    cfg    = _load_pipeline()
    pipeline = cfg["pipeline"]
    modules  = cfg["modules"]
    dry_run  = args.dry_run or pipeline.get("dry_run", False)

    if dry_run:
        print("=== DRY RUN — no GPU work will execute ===\n")
    else:
        free_mib = _vram_available_mib()
        print(f"VRAM available: {free_mib:.0f} MiB\n")

    results = {}
    summary = {"ok": 0, "skipped": 0, "failed": 0, "error": 0, "dry_run": 0, "timeout": 0}

    for name, mod_cfg in modules.items():
        if args.module and name != args.module:
            continue
        print(f"[{name}] ", end="", flush=True)
        r = _run_module(name, mod_cfg, cfg, dry_run)
        status = r.get("status", "unknown")
        summary[status] = summary.get(status, 0) + 1
        results[name] = r
        note = r.get("reason") or r.get("steps") or ""
        print(f"{status}" + (f" — {note}" if note else ""))

    print(f"\n── Summary ──────────────────────────────")
    for k, v in summary.items():
        if v:
            print(f"  {k}: {v}")

    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "dry_run": dry_run, "results": results, "summary": summary}
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(out, indent=2))
    print(f"\nResults → {RESULTS_FILE}")

    if summary.get("failed", 0) > 0 or summary.get("error", 0) > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
