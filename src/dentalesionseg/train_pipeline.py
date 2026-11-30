"""Training pipeline for DentaLesionSeg (UNet ResNet-34, binary segmentation)."""
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler

from .model import build_model
from .data import LesionDataset


def dice_loss(logits, targets, eps=1e-6):
    prob = torch.sigmoid(logits)
    inter = (prob * targets).sum(dim=(2, 3))
    union = prob.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    return (1.0 - (2.0 * inter + eps) / (union + eps)).mean()


def dice_score(logits, targets, threshold=0.5, eps=1e-6):
    pred = (torch.sigmoid(logits) >= threshold).float()
    inter = (pred * targets).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    return ((2.0 * inter + eps) / (union + eps)).mean().item()


def iou_score(logits, targets, threshold=0.5, eps=1e-6):
    pred = (torch.sigmoid(logits) >= threshold).float()
    inter = (pred * targets).sum(dim=(2, 3))
    union = (pred + targets).clamp(0, 1).sum(dim=(2, 3))
    return ((inter + eps) / (union + eps)).mean().item()


def train(config: dict) -> dict:
    device = config["device"]
    run_id = config["run_id"]
    out = Path(config["output"]) / run_id
    out.mkdir(parents=True, exist_ok=True)

    # Reproducibility
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    # Data
    train_ds = LesionDataset(config["train"], config["resolution"])
    val_ds   = LesionDataset(config["validation"], config["resolution"])
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=True,
        num_workers=0, generator=generator, drop_last=True)

    # Model
    model = build_model(num_classes=1, pretrained_encoder=config.get("initialization") == "imagenet")
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    bce = nn.BCEWithLogitsLoss()
    scaler = GradScaler(init_scale=128.0)

    es_patience = config.get("early_stop_patience", 0)
    es_metric   = config.get("early_stop_metric", "dice")
    es_delta    = config.get("early_stop_min_delta", 0.001)
    es_best     = None
    es_counter  = 0
    es_triggered = False

    checkpoints = []
    peak_alloc = peak_res = 0.0
    records = []
    start = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=config.get("amp", True)):
                logits = model(images)
                loss = 0.5 * bce(logits, masks) + 0.5 * dice_loss(logits, masks)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        if device == "cuda":
            torch.cuda.synchronize()
            peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated() / 2**20)
            peak_res   = max(peak_res,   torch.cuda.max_memory_reserved()  / 2**20)

        avg_loss = epoch_loss / max(1, len(train_loader))
        records.append({"epoch": epoch, "loss": avg_loss})

        # Checkpoint + early stopping at interval
        if epoch % config["checkpoint_every"] == 0 or epoch == config["epochs"]:
            ckpt_path = out / f"epoch-{epoch:04d}.pt"
            payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scaler": scaler.state_dict(), "epoch": epoch, "config": config}
            torch.save(payload, ckpt_path)
            checkpoints.append(str(ckpt_path))
            # Prune: keep last 2
            for old in checkpoints[:-2]:
                try: Path(old).unlink(missing_ok=True)
                except OSError: pass

            # Validation
            val_dice, val_iou = _evaluate(model, val_ds, device, config)
            model.train()

            if es_patience > 0:
                metric_val = val_dice if es_metric == "dice" else val_iou
                if es_best is None or metric_val > es_best + es_delta:
                    es_best, es_counter = metric_val, 0
                else:
                    es_counter += 1
                    if es_counter >= es_patience:
                        es_triggered = True

            print(f"epoch {epoch:4d} | loss {avg_loss:.4f} | val_dice {val_dice:.4f} | val_iou {val_iou:.4f}")

            if es_triggered:
                break

    # Final evaluation
    val_dice, val_iou = _evaluate(model, val_ds, device, config)
    result = {
        "run_id": run_id, "epochs": epoch, "losses": records,
        "checkpoints": checkpoints,
        "validation": {"dice": val_dice, "iou": val_iou},
        "elapsed_seconds": time.perf_counter() - start,
        "peak_allocated_mib": peak_alloc, "peak_reserved_mib": peak_res,
        "early_stop_triggered": es_triggered, "early_stop_best": es_best,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _evaluate(model, dataset, device, config):
    model.eval()
    total_dice = total_iou = 0.0
    n = 0
    loader = torch.utils.data.DataLoader(dataset, batch_size=config["batch_size"],
                                          shuffle=False, num_workers=0)
    with torch.inference_mode():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            total_dice += dice_score(logits, masks) * images.size(0)
            total_iou  += iou_score(logits,  masks) * images.size(0)
            n += images.size(0)
    return total_dice / max(1, n), total_iou / max(1, n)
