"""Split a COCO annotations.json into train/validation/test partitions.

Usage:
    .venv\Scripts\python.exe -B scripts/split_dataset.py [--src PATH] [--dst PATH]

The split is patient-level to avoid data leakage.
With 5 IOP-Compass patients, the official assignment gives 3/1/1 (train/val/test).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

OFFICIAL_ASSIGNMENT_IOP_V1 = {
    "patient_100": "train",
    "patient_299": "train",
    "patient_498": "train",
    "patient_696": "validation",
    "patient_895": "test",
}


def main():
    parser = argparse.ArgumentParser(description="Split COCO dataset into train/val/test")
    parser.add_argument(
        "--src", default="data/processed/iop_v1/annotations.json",
        help="Path to full COCO annotations JSON",
    )
    parser.add_argument(
        "--dst", default="data/processed/iop_v1",
        help="Output directory (train.json, val.json, test.json written here)",
    )
    parser.add_argument(
        "--official", action="store_true", default=True,
        help="Use official IOP-v1 assignment (3/1/1)",
    )
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        sys.exit(f"Source not found: {src}")

    full_doc = json.loads(src.read_text(encoding="utf-8"))
    dst.mkdir(parents=True, exist_ok=True)

    from dentatoothseg.data.splits import make_splits

    documents, manifest = make_splits(
        full_doc,
        seed=42,
        official=OFFICIAL_ASSIGNMENT_IOP_V1,
    )

    split_counts = {}
    for split, doc in documents.items():
        out_path = dst / f"{split}.json"
        out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        n_imgs = len(doc["images"])
        n_anns = len(doc["annotations"])
        split_counts[split] = {"images": n_imgs, "annotations": n_anns}
        print(f"  {split:12s}: {n_imgs} images, {n_anns} annotations -> {out_path}")

    manifest_path = dst / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  manifest    -> {manifest_path}")
    print(f"\nPatient assignments:")
    for p, s in OFFICIAL_ASSIGNMENT_IOP_V1.items():
        print(f"  {p}: {s}")


if __name__ == "__main__":
    main()
