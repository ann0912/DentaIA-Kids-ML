import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

def main():
    report=json.loads(Path("reports/smoke.json").read_text(encoding="utf-8"))
    required=("forward","backward","optimizer_step","inference","checkpoint_reload")
    if not all(report.get(key) is True for key in required):
        raise SystemExit("Functional smoke test failed")
    print("Functional synthetic checks passed. Clinical metrics pending a real annotated dataset.")

if __name__ == "__main__":
    if "--experiment" in sys.argv:
        from dentatoothseg.experiment_cli import evaluate_main
        evaluate_main()
    else:
        main()
