"""QualityDataset: loads image + binary quality label from a split JSON."""
import json
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

TRAIN_TRANSFORMS = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

EVAL_TRANSFORMS = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class QualityDataset(torch.utils.data.Dataset):
    def __init__(self, split_json: str, augment: bool = False):
        self.records = json.loads(Path(split_json).read_text(encoding="utf-8"))
        self.transform = TRAIN_TRANSFORMS if augment else EVAL_TRANSFORMS

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        image = Image.open(rec["image"]).convert("RGB")
        label = torch.tensor(rec["label"], dtype=torch.float32)
        return self.transform(image), label
