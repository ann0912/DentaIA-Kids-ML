"""Phase 3 full GPU integration: train → eval → checkpoint → reload → inference → contract.

Creates run directory runs/synthetic-integration-v3/.
Uses max 1 epoch / 3 optimizer steps on synthetic data.

Usage:
    .venv\Scripts\python.exe -B scripts/integrate_phase3.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from dentatoothseg.config import load_experiment
from dentatoothseg.pipeline import train, evaluate, prediction_contract, datasets, create_model
from dentatoothseg.checkpoint import load_experiment as restore_checkpoint
from dentatoothseg.data.synthetic import sample


CONFIG_PATH = "configs/integration_v3.toml"


def phase_reload(checkpoint_path: str) -> dict:
    """Reload last checkpoint using the config saved alongside it."""
    run_dir = Path(checkpoint_path).parent
    saved_config = json.loads((run_dir / "config.json").read_text())

    model = create_model(saved_config)
    optimizer = torch.optim.SGD(model.parameters(), lr=saved_config["learning_rate"],
                                momentum=0.9, weight_decay=saved_config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0,
                                  enabled=saved_config["amp"] and saved_config["device"] == "cuda")
    generator = torch.Generator().manual_seed(saved_config["seed"])

    state = restore_checkpoint(checkpoint_path, model, optimizer, saved_config, scaler, generator)
    return {"reloaded": True, "checkpoint_step": state["step"], "checkpoint_epoch": state["epoch"],
            "reload_config": saved_config}


def phase_inference(checkpoint_path: str, run_id: str) -> dict:
    """Run model inference on one synthetic image and produce a contract."""
    run_dir = Path(checkpoint_path).parent
    config = json.loads((run_dir / "config.json").read_text())

    model = create_model(config)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                momentum=0.9, weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0,
                                  enabled=config["amp"] and config["device"] == "cuda")
    generator = torch.Generator().manual_seed(config["seed"])
    restore_checkpoint(checkpoint_path, model, optimizer, config, scaler, generator)

    model.eval()
    image, _ = sample(config["resolution"])
    _, h, w = image.shape

    if config["device"] == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with torch.inference_mode():
        prediction = model([image.to(config["device"])])[0]
    elapsed = time.perf_counter() - t0
    peak_mib = (torch.cuda.max_memory_allocated() / 2**20
                if config["device"] == "cuda" else 0.0)

    prediction_cpu = {k: v.cpu() for k, v in prediction.items()}
    contract = prediction_contract(prediction_cpu, 1, w, h, run_id, "v3")

    return {
        "inference_seconds": round(elapsed, 6),
        "inference_peak_mib": round(peak_mib, 3),
        "num_instances": len(contract["instances"]),
        "contract_schema": contract["schema_version"],
        "contract_model": contract["model_name"],
        "sample_instance": contract["instances"][0] if contract["instances"] else None,
    }


def phase_contract_validation(inference_result: dict) -> dict:
    """Validate the contract fields returned by inference."""
    errors = []
    if inference_result.get("contract_schema") != "1.0":
        errors.append("wrong schema_version")
    instances = inference_result.get("num_instances", -1)
    if instances < 0:
        errors.append("num_instances < 0")
    if inference_result.get("contract_model") != "maskrcnn_resnet50_fpn":
        errors.append("wrong model_name")
    inst = inference_result.get("sample_instance")
    if inst is not None:
        if inst.get("review_status") != "pending_professional_review":
            errors.append("wrong review_status")
        if "fdi" not in inst:
            errors.append("missing fdi field")
        if "mask" not in inst:
            errors.append("missing mask field")
    return {"valid": len(errors) == 0, "errors": errors}


def main():
    print("=== Phase 3 Full GPU Integration (v3) ===\n")

    config = load_experiment(CONFIG_PATH)
    print(f"Config: run_id={config['run_id']}, max_steps={config['max_steps']}, "
          f"device={config['device']}, amp={config['amp']}\n")

    # 1. Train + eval + checkpoint
    print("[1/5] Training …")
    t_start = time.perf_counter()
    result = train(config)
    train_seconds = time.perf_counter() - t_start
    print(f"      steps={result['steps']}, checkpoints={len(result['checkpoints'])}")
    print(f"      training VRAM: {result['training_peak_allocated_mib']:.1f} MiB allocated, "
          f"{result['training_peak_reserved_mib']:.1f} MiB reserved")

    # 2. Eval summary
    val = result["validation"]
    print(f"\n[2/5] Evaluation done:")
    print(f"      mask_ap={val['mask_ap']:.4f}, mask_ap50={val['mask_ap50']:.4f}")
    print(f"      eval VRAM: {val['peak_allocated_mib']:.1f} / {val['peak_reserved_mib']:.1f} MiB")

    # 3. Reload last checkpoint
    last_ckpt = result["checkpoints"][-1]
    print(f"\n[3/5] Reloading checkpoint: {last_ckpt}")
    reload_info = phase_reload(last_ckpt)
    print(f"      reload OK, epoch={reload_info['checkpoint_epoch']}, "
          f"step={reload_info['checkpoint_step']}")

    # 4. Inference
    print(f"\n[4/5] Inference …")
    inf_result = phase_inference(last_ckpt, config["run_id"])
    print(f"      instances={inf_result['num_instances']}, "
          f"elapsed={inf_result['inference_seconds']:.4f}s, "
          f"VRAM={inf_result['inference_peak_mib']:.1f} MiB")

    # 5. Contract validation
    print(f"\n[5/5] Contract validation …")
    contract_check = phase_contract_validation(inf_result)
    if contract_check["valid"]:
        print("      Contract VALID ✓")
    else:
        print(f"      Contract INVALID: {contract_check['errors']}")
        sys.exit(1)

    # Assemble full result
    full = {
        "run_id": result["run_id"],
        "phase": "phase3_full_integration",
        "steps": result["steps"],
        "train_seconds": round(train_seconds, 3),
        "training_peak_allocated_mib": result["training_peak_allocated_mib"],
        "training_peak_reserved_mib": result["training_peak_reserved_mib"],
        "losses": result["losses"],
        "checkpoints": result["checkpoints"],
        "validation": val,
        "reload": reload_info,
        "inference": inf_result,
        "contract_validation": contract_check,
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "amp_initial_scale": 128.0,
        "amp_fix": "init_scale reduced from 65536 to 128 to avoid NaN gradients",
    }

    out_path = Path(result["checkpoints"][0]).parent / "results_full.json"
    out_path.write_text(json.dumps(full, indent=2))
    print(f"\nFull results saved → {out_path}")
    print(f"\nTotal wall time: {full['total_seconds']:.1f}s")
    print("Phase 3 integration COMPLETE.")
    return full


if __name__ == "__main__":
    main()
