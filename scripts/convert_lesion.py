"""Convert dental lesion dataset to train/val/test split JSON files.

Source: "Oral screening of dental calculus, gingivitis and dental caries
through segmentation on intraoral photographic images using deep learning"

Images: data/raw/dental_lesion_dataset/Intelligent diagnostic data set/images/
Labels: data/raw/dental_lesion_dataset/Intelligent diagnostic data set/lables/
Masks are grayscale PNGs with values 0=background, >0=any lesion class.

Output JSON schema:
  [{"image": "...", "mask": "..."}, ...]
"""
import json
import os
import random
from pathlib import Path

DATASET_ROOT = Path("data/raw/dental_lesion_dataset/Intelligent diagnostic data set")
OUT_DIR = Path("data/processed/lesion_v1")
SEED = 42
VAL_RATIO = 0.10
TEST_RATIO = 0.10

def main():
    img_dir = DATASET_ROOT / "images"
    lbl_dir = DATASET_ROOT / "lables"

    img_stems = {f.stem: f for f in img_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")}
    lbl_stems = {f.stem: f for f in lbl_dir.iterdir() if f.suffix.lower() == ".png"}

    paired = sorted(img_stems.keys() & lbl_stems.keys())
    print(f"Paired image+mask samples: {len(paired)}")
    print(f"Images without mask (skipped): {len(img_stems) - len(paired)}")

    rng = random.Random(SEED)
    rng.shuffle(paired)

    n = len(paired)
    n_test = max(1, int(n * TEST_RATIO))
    n_val  = max(1, int(n * VAL_RATIO))
    n_train = n - n_val - n_test

    splits = {
        "train":      paired[:n_train],
        "validation": paired[n_train:n_train + n_val],
        "test":       paired[n_train + n_val:],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, stems in splits.items():
        records = [
            {"image": str(img_stems[s].resolve()), "mask": str(lbl_stems[s].resolve())}
            for s in stems
        ]
        path = OUT_DIR / f"{split}.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"  {split}: {len(records)} pairs -> {path}")

    # Manifest
    manifest = {
        "source": "Intelligent diagnostic data set (calculus/gingivitis/caries)",
        "license": "academic non-commercial — cite: Oral screening of dental calculus, gingivitis and dental caries through segmentation on intraoral photographic images using deep learning",
        "mask_encoding": "grayscale PNG, 0=background, >0=any lesion class (binarised during training)",
        "splits": {k: len(v) for k, v in splits.items()},
        "seed": SEED,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest -> {OUT_DIR / 'manifest.json'}")

if __name__ == "__main__":
    main()
