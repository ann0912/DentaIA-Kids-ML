"""Convert IOP-Compass-v3 annotations to COCO instance segmentation format.

Reads: data/raw/iop_compass_samples/IOP-Compass-v3/Patient_NNN/IOP_View_NNN.{png,json}
Writes:
  data/processed/iop_v1/images/Patient_NNN/IOP_View_NNN.png  (resized to max_side=1500)
  data/processed/iop_v1/annotations.json  (single-file COCO, no train/val/test split yet)

License note: CC BY-NC-SA 4.0 — academic non-commercial use, cite MICCAI 2024.
Clinical note: This dataset contains adult permanent dentition. NOT a pediatric sample.
  Use for pipeline verification only. Do not make generalization claims.

Usage:
    .venv\Scripts\python.exe -B scripts/convert_iop.py [--src PATH] [--dst PATH] [--max-side N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MAX_SIDE_DEFAULT = 1500


def _scale_polygon(contour: list, sx: float, sy: float, w: int, h: int) -> list[float]:
    flat: list[float] = []
    for point in contour:
        x = max(0.0, min(float(point[0]) * sx, float(w)))
        y = max(0.0, min(float(point[1]) * sy, float(h)))
        flat.extend([x, y])
    return flat


def _bbox_from_polygon(flat: list[float]) -> tuple[float, float, float, float]:
    xs = flat[0::2]
    ys = flat[1::2]
    x0, y0 = min(xs), min(ys)
    x1, y1 = max(xs), max(ys)
    return x0, y0, x1 - x0, y1 - y0


def _polygon_area(flat: list[float]) -> float:
    """Shoelace formula — absolute value of signed area."""
    pts = list(zip(flat[0::2], flat[1::2]))
    n = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
               for i in range(n))
    return abs(area) / 2.0


def convert(src: Path, dst: Path, max_side: int) -> dict:
    from PIL import Image

    patient_dirs = sorted(d for d in src.iterdir() if d.is_dir() and d.name.startswith("Patient_"))
    if not patient_dirs:
        raise FileNotFoundError(f"No Patient_NNN directories found in {src}")

    img_dir = dst / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    coco: dict = {
        "info": {
            "description": "IOP-Compass v3 — 5 patients, single class: tooth",
            "license": "CC BY-NC-SA 4.0",
            "citation": "Cite MICCAI 2024 AImageLab (Univ. Modena). See LICENSE_AND_CITATION.txt.",
            "clinical_note": "Adult permanent dentition. NOT a pediatric sample.",
            "max_side_px": max_side,
        },
        "categories": [{"id": 1, "name": "tooth"}],
        "images": [],
        "annotations": [],
    }
    image_id = 0
    ann_id = 0
    skipped = 0

    for patient_dir in patient_dirs:
        patient_id = patient_dir.name.lower().replace("-", "_")
        out_patient_dir = img_dir / patient_dir.name
        out_patient_dir.mkdir(exist_ok=True)

        for json_path in sorted(patient_dir.glob("*.json")):
            png_path = json_path.with_suffix(".png")
            if not png_path.exists():
                print(f"  [WARN] No PNG for {json_path.name} — skipping", file=sys.stderr)
                continue

            with Image.open(png_path) as im:
                if im.mode != "RGB":
                    im = im.convert("RGB")
                orig_w, orig_h = im.size
                scale = min(1.0, max_side / max(orig_w, orig_h))
                if scale < 1.0:
                    new_w = round(orig_w * scale)
                    new_h = round(orig_h * scale)
                    im_out = im.resize((new_w, new_h), Image.LANCZOS)
                else:
                    new_w, new_h = orig_w, orig_h
                    im_out = im

                out_png = out_patient_dir / png_path.name
                im_out.save(str(out_png), format="PNG", optimize=False)

            sha256 = hashlib.sha256(out_png.read_bytes()).hexdigest()
            sx = new_w / orig_w
            sy = new_h / orig_h

            image_id += 1
            rel_path = out_png.relative_to(img_dir).as_posix()

            coco["images"].append({
                "id": image_id,
                "file_name": rel_path,
                "width": new_w,
                "height": new_h,
                "patient_id": patient_id,
                "sha256": sha256,
            })

            ann_data = json.loads(json_path.read_text(encoding="utf-8"))
            for tooth in ann_data.get("teeth", []):
                contour = tooth.get("contour", [])
                if len(contour) < 3:
                    skipped += 1
                    continue

                flat = _scale_polygon(contour, sx, sy, new_w, new_h)
                if len(flat) < 6:
                    skipped += 1
                    continue

                x0, y0, pw, ph = _bbox_from_polygon(flat)
                # Expand bbox by 0.5px so rasterized boundary pixels stay inside
                x = max(0.0, x0 - 0.5)
                y = max(0.0, y0 - 0.5)
                x2 = min(float(new_w), x0 + pw + 0.5)
                y2 = min(float(new_h), y0 + ph + 0.5)
                w = x2 - x
                h = y2 - y
                if w <= 0 or h <= 0:
                    skipped += 1
                    continue

                ann_id += 1
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "iscrowd": 0,
                    "segmentation": [flat],
                    "bbox": [x, y, w, h],
                    "fdi_num": tooth.get("FDI_NUM"),
                    "arch": tooth.get("arch"),
                })

    return coco, {"images": image_id, "annotations": ann_id, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description="Convert IOP-Compass-v3 to COCO")
    parser.add_argument(
        "--src", default="data/raw/iop_compass_samples/IOP-Compass-v3",
        help="Path to IOP-Compass-v3 directory",
    )
    parser.add_argument(
        "--dst", default="data/processed/iop_v1",
        help="Output directory",
    )
    parser.add_argument("--max-side", type=int, default=MAX_SIDE_DEFAULT)
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        sys.exit(f"Source not found: {src}")

    print(f"Converting {src} -> {dst} (max_side={args.max_side})")
    coco, stats = convert(src, dst, args.max_side)

    out_json = dst / "annotations.json"
    out_json.write_text(json.dumps(coco, indent=2), encoding="utf-8")

    print(f"  images:      {stats['images']}")
    print(f"  annotations: {stats['annotations']}")
    print(f"  skipped:     {stats['skipped']}")
    print(f"  -> {out_json}")


if __name__ == "__main__":
    main()
