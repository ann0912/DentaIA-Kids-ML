import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
from dentatoothseg.model import build_model
from dentatoothseg.data.synthetic import sample

def main():
    parser=argparse.ArgumentParser(description="Synthetic checkpoint inference")
    parser.add_argument("--checkpoint",default="runs/smoke/last.pt")
    args=parser.parse_args()
    payload=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    model=build_model(payload["config"]).cuda().eval()
    model.load_state_dict(payload["model"])
    image,_=sample(payload["config"]["resolution"])
    with torch.inference_mode():
        result=model([image.cuda()])[0]
    assert len(result["masks"]) > 0 and torch.isfinite(result["masks"]).all()
    print("Synthetic inference masks:",tuple(result["masks"].shape))

if __name__ == "__main__":
    if "--experiment" in sys.argv:
        from dentatoothseg.experiment_cli import predict_main
        predict_main()
    else:
        main()
