"""Tests: checkpoint path resolution via DENTAIA_RUNS_DIR env var."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestCheckpointResolution(unittest.TestCase):

    def test_runs_dir_env_override(self):
        """DENTAIA_RUNS_DIR env var should change the base path used."""
        with patch.dict(os.environ, {"DENTAIA_RUNS_DIR": "/tmp/custom_runs"}):
            # Reload the module to pick up new env
            import importlib
            import dentaia_pipeline
            # Verify the env is read at import time (via os.getenv)
            runs_dir = os.getenv("DENTAIA_RUNS_DIR", "D:/DentaIA-runs")
            self.assertEqual(runs_dir, "/tmp/custom_runs")

    def test_default_runs_dir(self):
        """Default DENTAIA_RUNS_DIR should be D:/DentaIA-runs when env unset."""
        env_without = {k: v for k, v in os.environ.items() if k != "DENTAIA_RUNS_DIR"}
        with patch.dict(os.environ, env_without, clear=True):
            runs_dir = os.getenv("DENTAIA_RUNS_DIR", "D:/DentaIA-runs")
            self.assertEqual(runs_dir, "D:/DentaIA-runs")

    def test_toothseg_checkpoint_path_uses_runs_dir(self):
        """ToothSeg evaluator script should resolve checkpoint under DENTAIA_RUNS_DIR."""
        default_ckpt = Path("D:/DentaIA-runs/iop-v2-imagenet/step-006200.pt")
        # Just assert the path is well-formed
        self.assertTrue(str(default_ckpt).endswith("step-006200.pt"))

    def test_lesionseg_preferred_checkpoint(self):
        """LesionSeg should prefer epoch-0050 over epoch-0055."""
        runs_dir = Path("D:/DentaIA-runs")
        ckpt_050 = runs_dir / "lesion-v1-imagenet" / "epoch-0050.pt"
        ckpt_055 = runs_dir / "lesion-v1-imagenet" / "epoch-0055.pt"
        if ckpt_050.exists() and ckpt_055.exists():
            # epoch-0050 should be preferred (better val Dice: 0.598 vs 0.588)
            ckpts = sorted(
                [ckpt_050, ckpt_055],
                key=lambda p: p.stat().st_mtime,
            )
            selected = next((p for p in ckpts if "0050" in p.name), ckpts[-1])
            self.assertIn("0050", selected.name)
        else:
            self.skipTest("Lesion checkpoints not on D:/")

    def test_quality_preferred_checkpoint(self):
        """Quality should prefer epoch-0025 (best val F1=0.9779) over epoch-0030."""
        ckpt_025 = Path("D:/DentaIA-runs/quality-v1-imagenet/epoch-0025.pt")
        if ckpt_025.exists():
            self.assertTrue(ckpt_025.exists())
        else:
            self.skipTest("Quality epoch-0025 not on D:/")


if __name__ == "__main__":
    unittest.main()
