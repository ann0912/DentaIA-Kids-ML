"""Strict COCO instance adapter. Polygon/compressed RLE decoding uses COCO API."""
import copy
import json
import math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .contracts import validate


def integer(value):
    return type(value) is int and value >= 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_segmentation(segmentation, height, width):
    if isinstance(segmentation, list):
        if not segmentation:
            raise ValueError("Empty segmentation")
        for polygon in segmentation:
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                raise ValueError("Polygon requires at least three coordinate pairs")
            if not all(number(value) for value in polygon):
                raise ValueError("Nonfinite polygon")
            points = list(zip(polygon[::2], polygon[1::2]))
            if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
                raise ValueError("Polygon outside image")
            area = sum(x*y2-x2*y for (x,y),(x2,y2) in zip(points, points[1:]+points[:1]))
            if area == 0:
                raise ValueError("Degenerate polygon")
    elif isinstance(segmentation, dict):
        if segmentation.get("size") != [height, width]:
            raise ValueError("RLE dimensions mismatch")
        counts = segmentation.get("counts")
        if isinstance(counts, list):
            if not counts or not all(integer(value) for value in counts) or sum(counts) != height*width:
                raise ValueError("Invalid RLE run lengths")
        elif not isinstance(counts, str) or not counts or any(not 48 <= ord(c) <= 111 for c in counts):
            raise ValueError("Invalid compressed RLE")
    else:
        raise ValueError("Unsupported segmentation")


def decode(segmentation, height, width):
    validate_segmentation(segmentation, height, width)
    if isinstance(segmentation, dict) and isinstance(segmentation["counts"], list):
        flat = np.zeros(height*width, dtype=np.uint8)
        offset = 0
        for index, count in enumerate(segmentation["counts"]):
            flat[offset:offset+count] = index % 2
            offset += count
        return torch.from_numpy(flat.reshape((height, width), order="F").copy())
    try:
        from pycocotools import mask as mask_api
    except ImportError as error:
        raise RuntimeError("Polygon/compressed RLE decoding requires pycocotools==2.0.11") from error
    try:
        if isinstance(segmentation, list):
            encoded = mask_api.merge(mask_api.frPyObjects(segmentation, height, width))
        else:
            encoded = dict(segmentation, counts=segmentation["counts"].encode("ascii"))
        result = mask_api.decode(encoded)
    except Exception as error:
        raise ValueError("COCO mask decoding failed") from error
    if result.shape != (height, width):
        raise ValueError("Decoded mask dimensions mismatch")
    return torch.from_numpy(result.copy())


class CocoDataset(torch.utils.data.Dataset):
    def __init__(self, root, annotations):
        self.root = Path(root).resolve()
        self.document = json.loads(Path(annotations).read_text(encoding="utf-8"))
        self.images = self.document["images"]
        categories = self.document["categories"]
        if len(categories) != 1 or categories[0].get("name") != "tooth" or not integer(categories[0].get("id")):
            raise ValueError("Require a single unique tooth category")
        category_id = categories[0]["id"]
        self.annotations = {}
        paths = set()
        for record in self.images:
            identifier = record["id"]
            if not integer(identifier) or identifier in self.annotations:
                raise ValueError("Invalid or duplicate image ID")
            if any(type(record[key]) is not int or record[key] <= 0 for key in ("height", "width")):
                raise ValueError("Invalid dimensions")
            path = (self.root / record["file_name"]).resolve()
            if not path.is_relative_to(self.root) or path in paths:
                raise ValueError("Escaping or duplicate image path")
            paths.add(path)
            patient = record.get("patient_id")
            if patient is not None and (not isinstance(patient, str) or not patient.strip()):
                raise ValueError("Invalid patient ID")
            self.annotations[identifier] = []
        records = {record["id"]: record for record in self.images}
        seen = set()
        for annotation in self.document["annotations"]:
            identifier = annotation["id"]
            if not integer(identifier) or identifier in seen or not integer(annotation["image_id"]) or annotation["image_id"] not in records:
                raise ValueError("Invalid, duplicate or orphan annotation ID")
            seen.add(identifier)
            if type(annotation["category_id"]) is not int or annotation["category_id"] != category_id:
                raise ValueError("Unknown category")
            if type(annotation.get("iscrowd", 0)) is not int or annotation.get("iscrowd", 0) != 0:
                raise ValueError("Crowd annotations unsupported")
            record = records[annotation["image_id"]]
            box = annotation["bbox"]
            if not isinstance(box, list) or len(box) != 4 or not all(number(v) for v in box):
                raise ValueError("Invalid bbox")
            x, y, w, h = box
            if not (x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= record["width"] and y+h <= record["height"]):
                raise ValueError("BBox outside image or degenerate")
            validate_segmentation(annotation["segmentation"], record["height"], record["width"])
            self.annotations[annotation["image_id"]].append(annotation)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        record = self.images[index]
        with Image.open(self.root / record["file_name"]) as picture:
            if picture.mode != "RGB" or picture.size != (record["width"], record["height"]):
                raise ValueError("RGB mode or declared dimensions mismatch")
            # EXIF orientation is deliberately not applied without transforming annotations.
            image = torch.from_numpy(np.array(picture)).permute(2, 0, 1).float()/255
        masks, boxes = [], []
        for annotation in self.annotations[record["id"]]:
            mask = decode(annotation["segmentation"], record["height"], record["width"])
            if "area" in annotation and (not number(annotation["area"]) or abs(annotation["area"]-mask.sum().item()) > 1):
                raise ValueError("Annotation area differs from raster mask")
            masks.append(mask)
            x, y, w, h = annotation["bbox"]
            boxes.append([x, y, x+w, y+h])
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "masks": torch.stack(masks) if masks else torch.zeros((0, *image.shape[1:]), dtype=torch.uint8),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "image_id": record["id"], "patient_id": record.get("patient_id"),
        }
        validate(image, target)
        return image, target

    def metadata(self, index):
        record = self.images[index]
        return copy.deepcopy({"image": record, "annotations": self.annotations[record["id"]],
                              "source": self.document.get("info", {})})


def model_target(target, device="cpu"):
    """Pass only model fields; retain source metadata outside model transforms."""
    return {key: target[key].to(device) for key in ("boxes", "labels", "masks")}


def collate_instances(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
