"""DentaIA Kids — CLI for single-image multimodel inference.

Usage:
    .venv\Scripts\python.exe -B scripts/run_pipeline.py \\
        --image PATH --age INT [--patient-id STR] [--visit-date YYYY-MM-DD] \\
        [--output PATH] [--no-depth]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def main():
    parser = argparse.ArgumentParser(description="DentaIA Kids multimodel inference")
    parser.add_argument("--image", required=True, help="Path to input image (JPG/PNG)")
    parser.add_argument("--age", type=int, default=10, help="Patient age in years")
    parser.add_argument("--patient-id", default=None)
    parser.add_argument("--visit-date", default=None, help="YYYY-MM-DD")
    parser.add_argument("--output", default=None, help="Save visualization to this path")
    parser.add_argument("--no-depth", action="store_true", help="Skip DentaDepth (faster)")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"ERROR: image not found: {img_path}", file=sys.stderr)
        sys.exit(1)

    pil_img = Image.open(img_path).convert("RGB")
    image = np.array(pil_img)

    print(f"[pipeline] loading models...", flush=True)
    from dentaia_pipeline.pipeline import DentaiaPipeline
    pipeline = DentaiaPipeline()

    print(f"[pipeline] running inference on {img_path.name} ({image.shape[1]}x{image.shape[0]})...", flush=True)
    result = pipeline.run(
        image=image,
        patient_age=args.age,
        patient_id=args.patient_id,
        visit_date=args.visit_date,
        include_depth=not args.no_depth,
    )

    # Build JSON summary (exclude raw mask data to keep it readable)
    summary = {
        "image": str(img_path),
        "size": f"{result.image_width}x{result.image_height}",
        "partial_result": result.partial_result,
        "errors": result.errors,
        "quality_acceptable": result.quality_acceptable,
        "quality_rules": {k: v for k, v in (result.quality_rules or {}).items()
                          if k in ("acceptable", "quality_score", "issues", "blur_score")},
        "quality_nn": result.quality_nn,
        "tooth_count": len(result.tooth_instances),
        "detection_count": len(result.detect_instances),
        "lesion_mask_present": result.lesion_mask is not None,
        "spatial_associations": result.spatial_associations,
        "fdi_assignments": result.fdi_assignments,
        "depth_available": result.depth is not None,
        "depth_note": (result.depth or {}).get("note"),
        "growth_summary": result.growth_summary,
        "processing_time_ms": result.processing_time_ms,
        "academic_disclaimer": result.academic_disclaimer,
    }
    print(json.dumps(summary, indent=2))

    # Visualization
    if args.output:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches

            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            ax.imshow(pil_img)
            ax.set_title(f"DentaIA — age {args.age}, {len(result.tooth_instances)} teeth, "
                         f"{len(result.detect_instances)} detections", fontsize=11)

            colors = ["#4FC3F7","#AED581","#FFD54F","#FF8A65","#CE93D8","#80DEEA","#FFCC02","#EF9A9A"]
            for i, inst in enumerate(result.tooth_instances):
                x1,y1,x2,y2 = inst["bbox"]
                rect = patches.Rectangle((x1,y1),x2-x1,y2-y1,
                                          linewidth=1.5, edgecolor=colors[i%len(colors)],
                                          facecolor="none")
                ax.add_patch(rect)
                fdi = inst.get("fdi")
                ax.text(x1+2, y1+12, fdi or f"T{i+1}",
                        color=colors[i%len(colors)], fontsize=8, fontweight="bold")

            for det in result.detect_instances:
                x1,y1,x2,y2 = det.get("bbox") or det.get("box", [0,0,0,0])
                label = det.get("class_name","?")
                score = det.get("score", 0)
                rect = patches.Rectangle((x1,y1),x2-x1,y2-y1,
                                          linewidth=2, edgecolor="#FF4444", facecolor="none",
                                          linestyle="--")
                ax.add_patch(rect)
                ax.text(x1+2, y2-4, f"{label} {score:.0%}",
                        color="#FF4444", fontsize=7)

            ax.axis("off")
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            plt.tight_layout()
            plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
            plt.close()
            print(f"[pipeline] visualization saved to {out_path}")
        except Exception as e:
            print(f"[pipeline] visualization failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
