"""Pseudo-label intraoral images for DentaQuality using the rules module.

Sources:
  - data/raw/dental_lesion_dataset/Intelligent diagnostic data set/images/
  - data/raw/iop_compass_samples/IOP-Compass-v3/

Output: data/processed/quality_v1/{train,validation,test}.json
Each record: {"image": <abs_path>, "label": 0|1, "quality_score": float,
              "issues": [...], "blur": float, "brightness": float, "contrast": float}
Label: 1=acceptable, 0=not_acceptable (per rules module)
Borderline: quality_score in [0.25, 0.60] → flagged for review (still included)
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from PIL import Image
from dentaquality.assessor import assess_quality

SOURCES = [
    Path("data/raw/dental_lesion_dataset/Intelligent diagnostic data set/images"),
    Path("data/raw/iop_compass_samples/IOP-Compass-v3"),
]
OUT_DIR = Path("data/processed/quality_v1")
SEED = 42
VAL_RATIO  = 0.10
TEST_RATIO = 0.10
BORDERLINE_LOW  = 0.25
BORDERLINE_HIGH = 0.60

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def collect_images():
    paths = []
    for src in SOURCES:
        if not src.exists():
            print(f"  [skip] {src} not found")
            continue
        for p in src.rglob("*"):
            if p.suffix.lower() in IMG_EXTS and p.is_file():
                paths.append(p)
    return paths


def main():
    images = collect_images()
    print(f"Found {len(images)} images")

    records = []
    n_acceptable = n_poor = n_borderline = 0
    for i, path in enumerate(images):
        try:
            img = Image.open(path)
            result = assess_quality(img, image_id=i, run_id="pseudolabel-v1")
        except Exception as e:
            print(f"  [skip] {path.name}: {e}")
            continue

        label = 1 if result.acceptable else 0
        borderline = BORDERLINE_LOW <= result.quality_score <= BORDERLINE_HIGH and not result.acceptable
        rec = {
            "image":         str(path.resolve()),
            "label":         label,
            "quality_score": result.quality_score,
            "issues":        result.issues,
            "blur":          result.blur_score,
            "brightness":    result.brightness,
            "contrast":      result.contrast,
            "borderline":    borderline,
        }
        records.append(rec)
        if label == 1:
            n_acceptable += 1
        else:
            n_poor += 1
        if borderline:
            n_borderline += 1

        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}/{len(images)} ...")

    print(f"\nTotal labeled: {len(records)}")
    print(f"  acceptable (label=1): {n_acceptable} ({100*n_acceptable//len(records)}%)")
    print(f"  poor       (label=0): {n_poor}       ({100*n_poor//len(records)}%)")
    print(f"  borderline (flagged): {n_borderline}")

    rng = random.Random(SEED)
    rng.shuffle(records)
    n = len(records)
    n_test = max(1, int(n * TEST_RATIO))
    n_val  = max(1, int(n * VAL_RATIO))

    splits = {
        "train":      records[:n - n_val - n_test],
        "validation": records[n - n_val - n_test : n - n_test],
        "test":       records[n - n_test:],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, data in splits.items():
        path = OUT_DIR / f"{split}.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        pos = sum(1 for r in data if r["label"] == 1)
        print(f"  {split}: {len(data)} samples (acceptable={pos}, poor={len(data)-pos})")

    manifest = {
        "source": "pseudo-labels from DentaQuality rules_v1 on dental_lesion_dataset + IOP-Compass-v3",
        "label_encoding": "1=acceptable (no quality issues), 0=not_acceptable",
        "borderline_definition": f"quality_score in [{BORDERLINE_LOW},{BORDERLINE_HIGH}] AND label=0 — review recommended",
        "thresholds": {"blur": 50, "dark": 40, "bright": 215, "contrast": 25},
        "splits": {k: len(v) for k, v in splits.items()},
        "seed": SEED,
        "note": "academic non-commercial. Labels are rule-based approximations, not clinician-validated.",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest -> {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
