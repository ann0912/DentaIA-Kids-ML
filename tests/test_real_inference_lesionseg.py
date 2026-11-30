"""Tests: real checkpoint inference for DentaLesionSeg (skipped if checkpoint absent)."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

CKPT = Path("D:/DentaIA-runs/lesion-v1-imagenet/epoch-0050.pt")


@unittest.skipUnless(CKPT.exists(), "LesionSeg epoch-0050 checkpoint not found on D:/")
class TestRealInferenceLesionSeg(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from dentalesionseg.model import build_model
        cls.model = build_model(num_classes=1, pretrained_encoder=False).eval()
        state = torch.load(str(CKPT), map_location="cpu", weights_only=True)
        cls.model.load_state_dict(state["model"])

    def test_output_shape_256(self):
        with torch.no_grad():
            out = self.model(torch.rand(1, 3, 256, 256))
        self.assertEqual(out.shape, (1, 1, 256, 256))

    def test_output_shape_384(self):
        with torch.no_grad():
            out = self.model(torch.rand(1, 3, 384, 384))
        self.assertEqual(out.shape, (1, 1, 384, 384))

    def test_sigmoid_in_range(self):
        with torch.no_grad():
            out = self.model(torch.rand(1, 3, 128, 128))
        prob = torch.sigmoid(out)
        self.assertTrue((prob >= 0).all())
        self.assertTrue((prob <= 1).all())


if __name__ == "__main__":
    unittest.main()
