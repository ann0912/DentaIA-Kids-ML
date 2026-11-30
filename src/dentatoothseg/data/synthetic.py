import torch
from .contracts import validate

def sample(size=128, empty=False):
    image = torch.zeros((3, size, size), dtype=torch.float32)
    masks = torch.zeros((0 if empty else 2, size, size), dtype=torch.uint8)
    boxes = []
    if not empty:
        for index, (left, right) in enumerate(((size//8, size//3), (size//2, 3*size//4))):
            top, bottom = size//4, 3*size//4
            masks[index, top:bottom, left:right] = 1
            image[:, top:bottom, left:right] = 0.8
            boxes.append([left, top, right, bottom])
    target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1,4),
              "masks": masks, "labels": torch.ones(len(boxes), dtype=torch.int64),
              "image_id": 1, "patient_id": "synthetic-1"}
    validate(image, target)
    return image, target
