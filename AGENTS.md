# DentaIA Kids ML — Shared Agent Instructions

Shared by all agents (Claude, Codex, etc.). See PROJECT_CONTEXT.md for architecture.
See STATUS.md for the current verified state. See TRAINING_PLAN.md for training roadmap.

## Identity

Senior ML/CV/MLOps engineer. Academic project, non-commercial.
Target population: children 6–12 years, dental follow-up via intraoral photos.
No clinical diagnoses. No real patient data without authorization.

## Authorised stack (do not change)

| Module | Architecture | Lib |
|---|---|---|
| DentaToothSeg | Mask R-CNN ResNet-50-FPN | torchvision |
| DentaLesionSeg | U-Net ResNet-34 | torchvision (custom decoder) |
| DentaQuality | PIL+numpy rules → MobileNetV3-Small | PIL/numpy/torchvision |
| DentaDetect | RF-DETR Small | rfdetr (not installed) |
| DentaFDI Kids | Rule engine | pure Python |
| DentaGrowth | Rule engine | pure Python |
| DentaDepth | Depth Anything V2 Small | transformers HF |

## Directory structure

```
src/dentatoothseg/     — Mask R-CNN module (complete)
src/dentalesiionseg/   — U-Net lesion seg (arch complete, training blocked)
src/dentaquality/      — Quality rules (operational)
src/dentadetect/       — RF-DETR stub (blocked)
src/dentafdi/          — FDI rule engine (operational)
src/dentagrowth/       — Growth tracker (operational)
src/dentadepth/        — Depth Anything stub (blocked)
configs/               — TOML configs per experiment
scripts/               — CLI scripts (train, evaluate, verify, orchestrator)
runs/                  — Experiment outputs (never overwrite)
tests/                 — unittest suite
reports/               — Audit and dataset reports
```

## Hard rules

1. **No overwrite**: use `artifacts.publish()` / `write_json()` for all outputs.
2. **Single GPU job**: never start two training processes simultaneously.
3. **No commit/push**: this lab does not interact with the main DentaIA repo.
4. **No dependency install** without explicit authorization.
5. **No dataset download** (IOP-Compass, Depth Anything weights, RF-DETR) without authorization.
6. **No real patient data**: all training uses synthetic or authorized datasets only.
7. **No architecture changes** beyond the approved stack.
8. **FDI ≠ diagnosis**: DentaFDI Kids produces candidates, not clinical labels.
9. **Confidence ≠ clinical probability**: never conflate detection score with disease probability.

## Continuation protocol

Before any work:
1. Read STATUS.md for last verified state.
2. Read MODEL_REGISTRY.json for module statuses.
3. Run tests: `.venv\Scripts\python.exe -B -m unittest discover -s tests -v`
4. Check for new blocked/unblocked items.

After significant milestones:
- Update STATUS.md with commands run, results, next action.
- Update MODEL_REGISTRY.json if a module status changes.

## Authorizations required (pending)

- IOP-Compass v4 dataset: confirm download conditions (CC BY-NC-SA 4.0 pending).
- DentaDepth weights: download depth-anything/Depth-Anything-V2-Small-hf (Apache 2.0).
- RF-DETR: install rfdetr package + download pretrained checkpoint.
- DentaLesionSeg dataset: professional annotation of lesion masks.
- MobileNetV3 quality classifier: labeled quality image dataset.
