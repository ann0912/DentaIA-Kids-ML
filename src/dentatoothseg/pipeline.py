import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from pycocotools import mask as mask_api
from .artifacts import write_json
from .model import build_model
from .checkpoint import save_experiment, load_experiment
from .data.synthetic import sample
from .data.coco import CocoDataset, collate_instances, model_target
from .data.splits import validate_splits
from .metrics import instance_overlap, mask_ap


class SyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, resolution, split):
        self.resolution, self.split = resolution, split

    def __len__(self):
        return 2 if self.split=="train" else 1

    def __getitem__(self, index):
        image,target=sample(self.resolution)
        if self.split != "train":
            image=torch.flip(image,[2])
            target["masks"]=torch.flip(target["masks"],[2])
            boxes=target["boxes"].clone()
            boxes[:,0],boxes[:,2]=self.resolution-target["boxes"][:,2],self.resolution-target["boxes"][:,0]
            target["boxes"]=boxes
        target["image_id"]=index+1
        target["patient_id"]=f"synthetic-{self.split}-{index}"
        return image,target


def datasets(config):
    if config["dataset"]=="synthetic":
        return {split:SyntheticDataset(config["resolution"],split) for split in ("train","validation","test")}
    documents={split:json.loads(Path(config[split]).read_text()) for split in ("train","validation","test")}
    validate_splits(documents)
    for split,document in documents.items():
        for image in document["images"]:
            path=(Path(config["root"])/image["file_name"]).resolve()
            if not path.is_relative_to(Path(config["root"]).resolve()):
                raise ValueError("Escaping image path")
            if hashlib.sha256(path.read_bytes()).hexdigest()!=image["sha256"]:
                raise ValueError("Image hash mismatch")
    return {split:CocoDataset(config["root"],config[split]) for split in documents}


def create_model(config):
    model=build_model(dict(config,detections_per_image=100))
    if config["initialization"]=="local":
        weights=torch.load(config["weights"],map_location="cpu",weights_only=True)
        model.load_state_dict(weights,strict=True)
    return model.to(config["device"])


def encode_mask(mask):
    encoded=mask_api.encode(np.asfortranarray(mask.cpu().numpy().astype(np.uint8)))
    encoded["counts"]=encoded["counts"].decode("ascii")
    return encoded


def prediction_contract(prediction, image_id, width, height, run_id, model_version):
    instances=[]
    for index,(box,score,mask) in enumerate(zip(prediction["boxes"],prediction["scores"],prediction["masks"]),1):
        if not torch.isfinite(box).all() or not torch.isfinite(score) or not torch.isfinite(mask).all():
            raise ValueError("Nonfinite prediction")
        instances.append({"instance_id":index,"category":"tooth","bbox":box.tolist(),
                          "score":float(score),"mask":encode_mask(mask[0]>=0.5),
                          "fdi":None,"review_status":"pending_professional_review"})
    return {"schema_version":"1.0","image_id":image_id,"run_id":run_id,
            "model_name":"maskrcnn_resnet50_fpn","model_version":model_version,
            "image_width":width,"image_height":height,"instances":instances}


def evaluate(model, dataset, device):
    model.eval()
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start=time.perf_counter()
    truth={"images":[],"categories":[{"id":1,"name":"tooth"}],"annotations":[]}
    predictions=[]
    totals={key:0 for key in ("tp","fp","fn","iou_sum","dice_sum","denominator")}
    for index in range(len(dataset)):
        image,target=dataset[index]
        height,width=image.shape[1:]
        with torch.inference_mode():
            result=model([image.to(device)])[0]
        result={key:value.cpu() for key,value in result.items()}
        masks=result["masks"][:,0]>=0.5
        overlap=instance_overlap(masks,result["scores"],target["masks"])
        for key in totals:
            totals[key]+=overlap[key]
        image_id=index+1
        truth["images"].append({"id":image_id,"width":width,"height":height})
        for mask in target["masks"]:
            encoded=encode_mask(mask)
            truth["annotations"].append({"id":len(truth["annotations"])+1,"image_id":image_id,
                "category_id":1,"iscrowd":0,"segmentation":encoded,"area":float(mask.sum()),
                "bbox":mask_api.toBbox(encoded).tolist()})
        for mask,score in zip(masks,result["scores"]):
            predictions.append({"image_id":image_id,"category_id":1,"score":float(score),
                                "segmentation":encode_mask(mask)})
    if device=="cuda":
        torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    denominator=totals["denominator"]
    return dict(mask_ap(truth,predictions),**totals,
                dice=totals["dice_sum"]/denominator if denominator else None,
                iou=totals["iou_sum"]/denominator if denominator else None,
                evaluation_seconds=seconds,images=len(dataset),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else 0,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device=="cuda" else 0)


def train(config, resume=None):
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    data=datasets(config)
    config=dict(config)
    config["data_hashes"]={split:hashlib.sha256(Path(config[split]).read_bytes()).hexdigest()
                           for split in ("train","validation","test")} if config["dataset"]=="coco" else {}
    model=create_model(config)
    optimizer=torch.optim.SGD(model.parameters(),lr=config["learning_rate"],
                              momentum=0.9,weight_decay=config["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",init_scale=128.0,enabled=config["amp"] and config["device"]=="cuda")
    generator=torch.Generator().manual_seed(config["seed"])
    epoch_start=cursor=step=0
    if resume:
        state=load_experiment(resume,model,optimizer,config,scaler,generator)
        epoch_start,cursor,step=state["epoch"],state["cursor"],state["step"]
    run=Path(config["output"])/config["run_id"]
    run.mkdir(parents=True,exist_ok=False)
    write_json(run/"config.json",config)
    start=time.perf_counter()
    records=[]
    checkpoints=[]
    peak_allocated=peak_reserved=0
    # Early stopping state
    es_patience=config.get("early_stop_patience",0)
    es_metric=config.get("early_stop_metric","mask_ap")
    es_min_delta=config.get("early_stop_min_delta",0.0)
    es_best=None
    es_counter=0
    es_triggered=False
    for epoch in range(epoch_start,config["epochs"]):
        # Stable per-epoch order permits exact cursor resume with workers=0 and deterministic datasets.
        order=torch.randperm(len(data["train"]),generator=torch.Generator().manual_seed(config["seed"]+epoch)).tolist()
        subset=torch.utils.data.Subset(data["train"],order[cursor:])
        loader=torch.utils.data.DataLoader(subset,batch_size=1,num_workers=0,
                   collate_fn=collate_instances,generator=generator)
        model.train()
        for images,targets in loader:
            if step>=config["max_steps"]:
                break
            if config["device"]=="cuda":
                torch.cuda.reset_peak_memory_stats()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=config["device"],enabled=config["amp"] and config["device"]=="cuda"):
                losses=model([image.to(config["device"]) for image in images],
                             [model_target(target,config["device"]) for target in targets])
                loss=sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradients=[p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise FloatingPointError("Nonfinite/missing gradients")
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            step+=1
            cursor+=1
            records.append({"epoch":epoch,"step":step,"losses":{k:float(v.detach()) for k,v in losses.items()}})
            if config["device"]=="cuda":
                torch.cuda.synchronize()
                peak_allocated=max(peak_allocated,torch.cuda.max_memory_allocated()/2**20)
                peak_reserved=max(peak_reserved,torch.cuda.max_memory_reserved()/2**20)
            if step%config["checkpoint_every"]==0 or step==config["max_steps"] or cursor==len(data["train"]):
                path=run/f"step-{step:06d}.pt"
                next_epoch=epoch+1 if cursor==len(data["train"]) else epoch
                next_cursor=0 if next_epoch>epoch else cursor
                save_experiment(path,model,optimizer,config,next_epoch,step,next_cursor,scaler,generator)
                checkpoints.append(str(path))
                # Prune: keep only the last 2 checkpoints to avoid filling disk
                for old in checkpoints[:-2]:
                    try:
                        Path(old).unlink(missing_ok=True)
                    except OSError:
                        pass
                # Early stopping check on validation
                if es_patience>0:
                    val_snapshot=evaluate(model,data["validation"],config["device"])
                    model.train()  # evaluate() sets model.eval(); restore training mode
                    metric_val=val_snapshot.get(es_metric) or 0.0
                    if es_best is None or metric_val>(es_best+es_min_delta):
                        es_best=metric_val
                        es_counter=0
                    else:
                        es_counter+=1
                        if es_counter>=es_patience:
                            es_triggered=True
                if es_triggered:
                    break
        if step>=config["max_steps"] or es_triggered:
            break
        cursor=0
    validation=evaluate(model,data["validation"],config["device"])
    result={"run_id":config["run_id"],"synthetic":config["dataset"]=="synthetic",
            "steps":step,"losses":records,"checkpoints":checkpoints,"validation":validation,
            "elapsed_seconds":time.perf_counter()-start,
            "training_peak_allocated_mib":peak_allocated,"training_peak_reserved_mib":peak_reserved,
            "early_stop_triggered":es_triggered,"early_stop_best":es_best}
    write_json(run/"results.json",result)
    return result
