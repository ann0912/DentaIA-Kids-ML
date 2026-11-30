import tomllib
from pathlib import Path

def load_config(path):
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    expected = {"seed", "device", "resolution", "batch_size", "learning_rate"}
    if set(config) != expected:
        raise ValueError("Unexpected or missing configuration fields")
    for key in ("seed", "resolution", "batch_size"):
        if type(config[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if config["seed"] < 0 or config["resolution"] < 64 or config["batch_size"] != 1:
        raise ValueError("Require nonnegative seed, resolution >=64 and batch_size=1")
    if config["device"] != "cuda":
        raise ValueError("This experiment requires CUDA")
    import math
    rate = config["learning_rate"]
    if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid learning rate")
    return config


def load_experiment(path):
    import math
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    required = {"run_id","seed","dataset","root","train","validation","test","resolution",
                "batch_size","epochs","max_steps","learning_rate","weight_decay","device",
                "workers","amp","initialization","weights","checkpoint_every","output"}
    optional = {"early_stop_patience","early_stop_metric","early_stop_min_delta"}
    if not required.issubset(set(config)) or not set(config).issubset(required | optional):
        raise ValueError("Missing or unknown experiment fields")
    for key in ("seed","resolution","batch_size","epochs","max_steps","workers","checkpoint_every"):
        if type(config[key]) is not int:
            raise ValueError(f"Invalid integer {key}")
    if config["seed"]<0 or config["resolution"]<64 or config["batch_size"]!=1 or config["epochs"]<1 or config["max_steps"]<1 or config["workers"]!=0 or config["checkpoint_every"]<1:
        raise ValueError("Invalid limits; initial pipeline requires batch=1 and workers=0")
    for key in ("learning_rate","weight_decay"):
        value=config[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:
            raise ValueError("Invalid optimizer configuration")
    if config["learning_rate"]==0 or type(config["amp"]) is not bool:
        raise ValueError("Invalid learning rate or AMP")
    if config["dataset"] not in ("synthetic","coco") or config["device"] not in ("cpu","cuda"):
        raise ValueError("Invalid dataset/device")
    if config["initialization"] not in ("random","local","imagenet") or (config["initialization"]=="local" and not config["weights"]):
        raise ValueError("Invalid initialization")
    for key in ("run_id","root","train","validation","test","weights","output"):
        if not isinstance(config[key],str):
            raise ValueError("Paths and identifiers must be strings")
    if not config["run_id"] or Path(config["run_id"]).name != config["run_id"] or config["run_id"] in (".",".."):
        raise ValueError("Invalid run ID")
    if config["dataset"]=="coco" and not all(config[k] for k in ("root","train","validation","test")):
        raise ValueError("COCO partition paths required")
    return config
