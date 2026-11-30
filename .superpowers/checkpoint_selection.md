# Checkpoint Selection — DentaIA Kids ML
**Date:** 2026-11-29

---

## DentaToothSeg

**Selected:** `D:/DentaIA-runs/iop-v2-imagenet/step-006200.pt`

**Rationale:**
- `early_stop_best = 0.6806` — the best mAP@50 seen on the validation set during training, at an intermediate step (~step 4000–5000 range, exact step not logged).
- `validation.mask_ap50 = 0.6317` — mAP@50 at the last saved checkpoint (step 6200), after early-stop fired.
- The pipeline keeps only the last 2 checkpoints. The best checkpoint (mAP@50 = 0.6806) was pruned from disk.
- **Only checkpoint on disk:** `step-006200.pt` (351 MB). This is the only usable option.
- **Limitation:** We are using the last checkpoint, not the best-val checkpoint. The best val checkpoint was pruned. Performance is 0.6806 (best val, unavailable) vs 0.6317 (last step, in use).

---

## DentaLesionSeg

**Selected:** `D:/DentaIA-runs/lesion-v1-imagenet/epoch-0050.pt`

**Rationale:**
- Training log shows validation Dice per checkpoint epoch:
  - Epoch 40: 0.6092 (best seen during training, early_stop_best = 0.6083)
  - Epoch 45: 0.6012
  - Epoch 50: 0.5980
  - Epoch 55: 0.5881 (final, results.json val.dice = 0.5881)
- Pipeline kept only last 2 checkpoints on disk: epoch-0050.pt and epoch-0055.pt.
- **Best available:** epoch-0050.pt (val Dice 0.5980 > epoch-0055.pt val Dice 0.5881).
- **Limitation:** Best checkpoint was epoch ~40 (Dice 0.6083), which was pruned. We are ~0.01 Dice points below the best-val performance.

---

## DentaQuality (MobileNetV3-Small)

**Selected:** `D:/DentaIA-runs/quality-v1-imagenet/epoch-0025.pt`

**Rationale:**
- Training log: epoch 25 had best val F1 = 0.9779 (early_stop_best = 0.9779). Epoch 30: val F1 = 0.9777.
- **Both checkpoints exist on disk:** epoch-0025.pt and epoch-0030.pt (both 18.5 MB).
- epoch-0025.pt is the best-val checkpoint and is available.
- **Selected by val metric (F1), not test metric.**

---

## Summary Table

| Model | Selected Checkpoint | Val Metric | Is Best-Val? | Limitation |
|---|---|---|---|---|
| DentaToothSeg | step-006200.pt | mAP@50=0.632 | No (best=0.681 pruned) | Best checkpoint pruned |
| DentaLesionSeg | epoch-0050.pt | Dice=0.598 | No (best=0.608 pruned) | Best checkpoint pruned |
| DentaQuality | epoch-0025.pt | F1=0.978 | Yes | — |
