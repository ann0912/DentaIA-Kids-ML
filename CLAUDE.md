# DentaIA Kids ML — Claude Instructions

**Start every session by reading AGENTS.md** for the full shared instruction set.
**Check STATUS.md** for the last verified state before making any changes.

## Quick reference

- Interpreter: `.venv\Scripts\python.exe`
- Tests: `.venv\Scripts\python.exe -B -m unittest discover -s tests -v`
- Phase 3 integration: `.venv\Scripts\python.exe -B scripts/integrate_phase3.py`
- Verify all modules: `.venv\Scripts\python.exe -B scripts/verify_all.py`
- Orchestrator dry-run: `.venv\Scripts\python.exe -B scripts/train_all.py --dry-run`

## Context files (read in order)

1. AGENTS.md — rules and architecture
2. PROJECT_CONTEXT.md — full architecture detail
3. STATUS.md — current verified state
4. TRAINING_PLAN.md — training roadmap and blockers
5. MODEL_REGISTRY.json — per-model status and metrics
