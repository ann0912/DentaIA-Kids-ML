"""Audit a converted COCO dataset without training or modifying source files."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image
from dentatoothseg.data.coco import CocoDataset


def audit(root, annotations):
    raw = Path(annotations).read_bytes()
    data = json.loads(raw)
    images = data.get("images", [])
    report = {
        "annotation_sha256": hashlib.sha256(raw).hexdigest(),
        "images": len(images), "annotated_instances": len(data.get("annotations", [])),
        "identifiable_patients": len({r["patient_id"] for r in images if isinstance(r.get("patient_id"), str) and r["patient_id"].strip()}),
        "images_without_patient": sum(not r.get("patient_id") for r in images),
        "views": dict(Counter(str(r.get("view", "unknown")) for r in images)),
        "dimensions": dict(Counter(f'{r.get("width")}x{r.get("height")}' for r in images)),
        "classes": data.get("categories", []), "errors": [], "decode_blocked": [],
        "corrupt_images": 0, "empty_masks": 0, "validated_images": 0,
    }
    for record in images:
        try:
            path = (Path(root) / record["file_name"]).resolve()
            if not path.is_relative_to(Path(root).resolve()):
                raise ValueError("Path escapes root")
            with Image.open(path) as image:
                image.load()
        except (OSError, ValueError, KeyError) as error:
            report["corrupt_images"] += 1
            report["errors"].append({"image_id": record.get("id"), "error": str(error)})
    try:
        dataset = CocoDataset(root, annotations)
    except (ValueError, KeyError, TypeError) as error:
        report["errors"].append({"schema": str(error)})
        report["status"] = "invalid_schema; mask audit incomplete"
        return report
    for index, record in enumerate(dataset.images):
        try:
            dataset[index]
            report["validated_images"] += 1
        except RuntimeError as error:
            report["decode_blocked"].append({"image_id": record["id"], "error": str(error)})
        except (ValueError, OSError, KeyError, TypeError) as error:
            report["empty_masks"] += int("Empty mask" in str(error))
            report["errors"].append({"image_id": record["id"], "error": str(error)})
    report["status"] = "passed" if not report["errors"] and not report["decode_blocked"] else "incomplete_or_invalid"
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit(args.root, args.annotations)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
