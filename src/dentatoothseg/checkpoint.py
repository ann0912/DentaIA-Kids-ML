import os
import random
from pathlib import Path
import torch
import torchvision

def save(path, model, optimizer, config, step):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                   step=step, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                   python_rng=random.getstate(), torch_version=str(torch.__version__),
                   torchvision_version=str(torchvision.__version__), classes=["background","tooth"],
                   initialization="random", synthetic=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)

def restore(path, model, optimizer, config):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["config"] != config or payload["classes"] != ["background","tooth"]:
        raise ValueError("Checkpoint configuration mismatch")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["rng"])
    torch.cuda.set_rng_state_all(payload["cuda_rng"])
    random.setstate(payload["python_rng"])
    return payload["step"]


def save_experiment(path, model, optimizer, config, epoch, step, cursor, scaler, generator):
    from .artifacts import publish
    payload = {
        "schema_version":1,"architecture":"maskrcnn_resnet50_fpn","classes":["background","tooth"],
        "config":config,"epoch":epoch,"step":step,"cursor":cursor,"model":model.state_dict(),
        "optimizer":optimizer.state_dict(),"scheduler":None,"scaler":scaler.state_dict(),
        "rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python_rng":random.getstate(),"loader_rng":generator.get_state(),
        "synthetic":config["dataset"]=="synthetic","torch_version":str(torch.__version__),
        "torchvision_version":str(torchvision.__version__)}
    publish(path, lambda temporary: torch.save(payload,temporary))

def load_experiment(path, model, optimizer, config, scaler, generator):
    payload = torch.load(path,map_location="cpu",weights_only=True)
    if payload.get("schema_version")!=1 or payload.get("architecture")!="maskrcnn_resnet50_fpn" or payload.get("classes")!=["background","tooth"]:
        raise ValueError("Incompatible checkpoint")
    ignored={"run_id","output","epochs","max_steps","checkpoint_every",
             "early_stop_patience","early_stop_metric","early_stop_min_delta"}
    if {k:v for k,v in payload["config"].items() if k not in ignored}!={k:v for k,v in config.items() if k not in ignored}:
        raise ValueError("Checkpoint configuration mismatch")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    torch.set_rng_state(payload["rng"])
    if payload["cuda_rng"]:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    random.setstate(payload["python_rng"])
    generator.set_state(payload["loader_rng"])
    return payload
