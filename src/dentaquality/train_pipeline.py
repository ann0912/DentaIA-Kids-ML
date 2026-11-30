"""MobileNetV3-Small training pipeline for DentaQuality binary classifier."""
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models
from torch.cuda.amp import GradScaler

from .data import QualityDataset


def build_mobilenet(pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v3_small(weights=weights)
    # Replace classifier head: 576 -> 1 (binary logit)
    in_features = net.classifier[3].in_features
    net.classifier[3] = nn.Linear(in_features, 1)
    return net


def train(config: dict) -> dict:
    device = config["device"]
    run_id = config["run_id"]
    out = Path(config["output"]) / run_id
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    train_ds = QualityDataset(config["train"],      augment=True)
    val_ds   = QualityDataset(config["validation"], augment=False)

    # Class weight to handle 83/16 imbalance: weight_pos = n_neg/n_pos
    labels = [r["label"] for r in __import__("json").loads(
        __import__("pathlib").Path(config["train"]).read_text(encoding="utf-8"))]
    n_pos = sum(labels); n_neg = len(labels) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=True,
        num_workers=0, generator=generator, drop_last=True)

    model = build_mobilenet(pretrained=config.get("initialization") == "imagenet").to(device)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = GradScaler(init_scale=128.0)

    es_patience = config.get("early_stop_patience", 0)
    es_delta    = config.get("early_stop_min_delta", 0.001)
    es_best = None; es_counter = 0; es_triggered = False

    checkpoints = []
    peak_alloc = peak_res = 0.0
    records = []
    start = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        for images, labels_b in train_loader:
            images, labels_b = images.to(device), labels_b.to(device).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=config.get("amp", True)):
                logits = model(images)
                loss = criterion(logits, labels_b)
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

        if epoch % config["checkpoint_every"] == 0 or epoch == config["epochs"]:
            ckpt_path = out / f"epoch-{epoch:04d}.pt"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch, "config": config}, ckpt_path)
            checkpoints.append(str(ckpt_path))
            for old in checkpoints[:-2]:
                try: Path(old).unlink(missing_ok=True)
                except OSError: pass

            val_acc, val_f1 = _evaluate(model, val_ds, device, config)
            model.train()
            print(f"epoch {epoch:4d} | loss {avg_loss:.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}")

            if es_patience > 0:
                if es_best is None or val_f1 > es_best + es_delta:
                    es_best, es_counter = val_f1, 0
                else:
                    es_counter += 1
                    if es_counter >= es_patience: es_triggered = True
            if es_triggered:
                break

    val_acc, val_f1 = _evaluate(model, val_ds, device, config)
    result = {
        "run_id": run_id, "epochs": epoch, "losses": records,
        "checkpoints": checkpoints,
        "validation": {"accuracy": val_acc, "f1": val_f1},
        "elapsed_seconds": time.perf_counter() - start,
        "peak_allocated_mib": peak_alloc, "peak_reserved_mib": peak_res,
        "early_stop_triggered": es_triggered, "early_stop_best": es_best,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _evaluate(model, dataset, device, config):
    model.eval()
    tp = fp = tn = fn = 0
    loader = torch.utils.data.DataLoader(dataset, batch_size=config["batch_size"],
                                          shuffle=False, num_workers=0)
    with torch.inference_mode():
        for images, labels_b in loader:
            images = images.to(device)
            logits = model(images).squeeze(1).cpu()
            preds  = (torch.sigmoid(logits) >= 0.5).long()
            gt     = labels_b.long()
            tp += ((preds == 1) & (gt == 1)).sum().item()
            fp += ((preds == 1) & (gt == 0)).sum().item()
            tn += ((preds == 0) & (gt == 0)).sum().item()
            fn += ((preds == 0) & (gt == 1)).sum().item()
    acc = (tp + tn) / max(1, tp + fp + tn + fn)
    prec = tp / max(1, tp + fp)
    rec  = tp / max(1, tp + fn)
    f1   = 2 * prec * rec / max(1e-9, prec + rec)
    return acc, f1
