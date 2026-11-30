"""Tests: real checkpoint inference for DentaQuality MobileNetV3."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

CKPT = Path("D:/DentaIA-runs/quality-v1-imagenet/epoch-0025.pt")


@unittest.skipUnless(CKPT.exists(), "Quality epoch-0025 checkpoint not found on D:/")
class TestRealInferenceQuality(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from dentaquality.train_pipeline import build_mobilenet
        cls.model = build_mobilenet(pretrained=False).eval()
        state = torch.load(str(CKPT), map_location="cpu", weights_only=True)
        cls.model.load_state_dict(state["model"])

    def _predict(self, pixel_value: int) -> float:
        img = np.full((224, 224, 3), pixel_value, dtype=np.uint8)
        t = TF.normalize(TF.to_tensor(img), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        with torch.no_grad():
            logit = self.model(t.unsqueeze(0))
        return torch.sigmoid(logit).item()

    def test_output_is_probability(self):
        prob = self._predict(128)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_no_grad_inference(self):
        """Verify inference works under no_grad."""
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        t = TF.normalize(TF.to_tensor(img), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        with torch.no_grad():
            out = self.model(t.unsqueeze(0))
        self.assertEqual(out.shape, (1, 1))

    def test_model_in_eval_mode(self):
        self.assertFalse(self.model.training)


if __name__ == "__main__":
    unittest.main()
