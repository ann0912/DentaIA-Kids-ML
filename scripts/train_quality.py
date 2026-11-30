"""Entry point for DentaQuality MobileNetV3-Small training."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import tomllib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    args = parser.parse_args()

    with open(args.experiment, "rb") as f:
        config = tomllib.load(f)

    from dentaquality.train_pipeline import train
    result = train(config)
    print(json.dumps({
        "run_id": result["run_id"],
        "epochs": result["epochs"],
        "validation": result["validation"],
        "early_stop_triggered": result["early_stop_triggered"],
        "early_stop_best": result["early_stop_best"],
        "elapsed_minutes": round(result["elapsed_seconds"] / 60, 1),
        "peak_allocated_mib": result["peak_allocated_mib"],
    }, indent=2))

if __name__ == "__main__":
    main()
