import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .config import load_experiment
from .pipeline import train, datasets, create_model, evaluate, prediction_contract
from .artifacts import write_json

def train_main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--experiment",required=True)
    parser.add_argument("--resume")
    args=parser.parse_args()
    print(json.dumps(train(load_experiment(args.experiment),args.resume),indent=2))

def load_model(path):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    if payload.get("architecture")!="maskrcnn_resnet50_fpn" or payload.get("classes")!=["background","tooth"]:
        raise ValueError("Incompatible checkpoint")
    config=dict(payload["config"],initialization="random",weights="")
    model=create_model(config)
    model.load_state_dict(payload["model"])
    return model.eval(),payload["config"]

def evaluate_main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--experiment",required=True,help="Trusted local checkpoint")
    parser.add_argument("--split",choices=["validation","test"],default="validation")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    model,config=load_model(args.experiment)
    result=evaluate(model,datasets(config)[args.split],config["device"])
    result.update(split=args.split,synthetic=config["dataset"]=="synthetic")
    write_json(args.output,result)

def predict_main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--experiment",required=True,help="Trusted local checkpoint")
    parser.add_argument("--image")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    model,config=load_model(args.experiment)
    if args.image:
        with Image.open(args.image) as picture:
            if picture.mode!="RGB":
                raise ValueError("RGB required")
            image=torch.from_numpy(np.array(picture)).permute(2,0,1).float()/255
        image_id=hashlib.sha256(Path(args.image).read_bytes()).hexdigest()
    else:
        if config["dataset"]!="synthetic":
            raise ValueError("--image required for real inference")
        image,target=datasets(config)["validation"][0]
        image_id=target["image_id"]
    with torch.inference_mode():
        prediction=model([image.to(config["device"])])[0]
    prediction={key:value.cpu() for key,value in prediction.items()}
    model_version=hashlib.sha256(Path(args.experiment).read_bytes()).hexdigest()
    write_json(args.output,prediction_contract(prediction,image_id,image.shape[2],image.shape[1],
                                              config["run_id"],model_version))
