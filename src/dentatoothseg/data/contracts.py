import torch

def validate(image, target):
    if image.dtype != torch.float32 or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected float32 RGB CHW image")
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Image values must be finite and in [0,1]")
    _, height, width = image.shape
    boxes, masks, labels = target["boxes"], target["masks"], target["labels"]
    count = len(labels)
    if boxes.dtype != torch.float32 or boxes.shape != (count, 4):
        raise ValueError("Invalid boxes")
    if labels.dtype != torch.int64 or labels.shape != (count,) or not (labels == 1).all():
        raise ValueError("Only tooth label 1 is supported")
    if masks.dtype != torch.uint8 or masks.shape != (count, height, width):
        raise ValueError("Invalid mask dimensions or dtype")
    if not ((masks == 0) | (masks == 1)).all():
        raise ValueError("Masks must be binary")
    if not torch.isfinite(boxes).all():
        raise ValueError("Boxes must be finite")
    for box, mask in zip(boxes, masks):
        x1, y1, x2, y2 = box.tolist()
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Box outside image or degenerate")
        ys, xs = mask.nonzero(as_tuple=True)
        if len(xs) == 0 or xs.min() < x1 or xs.max() >= x2 or ys.min() < y1 or ys.max() >= y2:
            raise ValueError("Empty mask or mask outside box")
    if type(target["image_id"]) is not int:
        raise ValueError("image_id must be integer")
    patient = target["patient_id"]
    if patient is not None and (not isinstance(patient, str) or not patient.strip()):
        raise ValueError("patient_id must be nonempty string or None")
