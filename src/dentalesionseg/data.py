"""LesionDataset: loads image+mask pairs from a split JSON file."""
import json
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image


class LesionDataset(torch.utils.data.Dataset):
    def __init__(self, split_json: str, resolution: int):
        self.records = json.loads(Path(split_json).read_text(encoding="utf-8"))
        self.resolution = resolution

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        image = Image.open(rec["image"]).convert("RGB")
        mask  = Image.open(rec["mask"]).convert("L")

        # Resize to (resolution, resolution) — must be divisible by 32
        size = (self.resolution, self.resolution)
        image = image.resize(size, Image.BILINEAR)
        mask  = mask.resize(size,  Image.NEAREST)

        image = TF.to_tensor(image)                           # (3, H, W) float32 in [0,1]
        image = TF.normalize(image, [0.485,0.456,0.406], [0.229,0.224,0.225])
        mask  = torch.from_numpy(__import__("numpy").array(mask, dtype="uint8"))
        mask  = (mask > 0).float().unsqueeze(0)               # (1, H, W) binary float

        return image, mask
