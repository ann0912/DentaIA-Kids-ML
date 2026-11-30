"""Tests: real checkpoint inference for DentaToothSeg (skipped if D:/ absent)."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

CKPT = Path("D:/DentaIA-runs/iop-v2-imagenet/step-006200.pt")


@unittest.skipUnless(CKPT.exists(), "ToothSeg checkpoint not found on D:/")
class TestRealInferenceToothSeg(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from dentatoothseg.model import build_model
        cfg = {"resolution": 800, "detections_per_image": 10, "initialization": "imagenet"}
        cls.model = build_model(cfg).eval()
        state = torch.load(str(CKPT), map_location="cpu", weights_only=True)
        cls.model.load_state_dict(state["model"])

    def test_output_has_boxes(self):
        with torch.no_grad():
            out = self.model([torch.rand(3, 64, 64)])
        self.assertIn("boxes", out[0])

    def test_output_has_masks(self):
        with torch.no_grad():
            out = self.model([torch.rand(3, 64, 64)])
        self.assertIn("masks", out[0])

    def test_output_has_scores(self):
        with torch.no_grad():
            out = self.model([torch.rand(3, 64, 64)])
        self.assertIn("scores", out[0])

    def test_no_grad_during_inference(self):
        """Verify inference runs correctly under no_grad context."""
        with torch.no_grad():
            out = self.model([torch.rand(3, 100, 100)])
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 1)


if __name__ == "__main__":
    unittest.main()
