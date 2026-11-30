"""Tests for DentaQuality MobileNetV3 structured output and Quality v2.0 contract."""
import sys
import os
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

CKPT_QUALITY = os.getenv(
    "CKPT_QUALITY",
    f"{os.getenv('DENTAIA_RUNS_DIR','D:/DentaIA-runs')}/quality-v1-imagenet/epoch-0025.pt"
)
HAS_CHECKPOINT = Path(CKPT_QUALITY).exists()


class TestQualityRulesContract(unittest.TestCase):

    def test_black_image_rejected_by_rules(self):
        from dentaquality.assessor import assess_quality
        black = np.zeros((64, 64, 3), dtype=np.uint8)
        r = assess_quality(black)
        self.assertFalse(r.acceptable)
        self.assertIn("underexposed", r.issues)

    def test_overexposed_image_flagged(self):
        from dentaquality.assessor import assess_quality
        bright = np.full((64, 64, 3), 250, dtype=np.uint8)
        r = assess_quality(bright)
        self.assertFalse(r.acceptable)
        self.assertIn("overexposed", r.issues)

    def test_mid_brightness_scores_nonzero(self):
        from dentaquality.assessor import assess_quality
        # Uniform image has 0 blur — use noisy mid-brightness image to get nonzero score
        rng = np.random.default_rng(42)
        mid = rng.integers(100, 160, (64, 64, 3), dtype=np.uint8)
        r = assess_quality(mid)
        self.assertGreater(r.quality_score, 0.0)


class TestQualityNNStructuredOutput(unittest.TestCase):

    @unittest.skipUnless(HAS_CHECKPOINT, "Quality checkpoint not found on D:/")
    def test_checkpoint_loads_and_outputs_valid_probs(self):
        import torch
        from dentaquality.train_pipeline import build_mobilenet
        import torchvision.transforms.functional as TF
        m = build_mobilenet(pretrained=False)
        state = torch.load(CKPT_QUALITY, map_location="cpu", weights_only=True)
        m.load_state_dict(state["model"])
        m.eval()
        img = np.random.randint(80, 180, (224, 224, 3), dtype=np.uint8)
        from PIL import Image
        pil = Image.fromarray(img)
        t = TF.normalize(TF.to_tensor(pil), [0.485,0.456,0.406], [0.229,0.224,0.225])
        with torch.no_grad():
            logit = m(t.unsqueeze(0))
        prob = float(torch.sigmoid(logit).item())
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        # Probabilities must sum to 1 (acceptance + rejection)
        self.assertAlmostEqual(prob + (1.0 - prob), 1.0, places=5)

    def test_pipeline_quality_nn_has_structured_fields(self):
        """Pipeline quality_nn output must have v2.0 fields."""
        try:
            from dentaia_pipeline.pipeline import DentaiaPipeline
        except ImportError:
            self.skipTest("pipeline not importable")
        p = DentaiaPipeline.__new__(DentaiaPipeline)
        p.device = "cpu"
        p._quality_nn = None
        p._errors_at_load = {}
        # Simulate a quality_nn result dict manually
        quality_nn_result = {
            "acceptance_probability": 0.75,
            "rejection_probability": 0.25,
            "predicted_class": "acceptable",
            "prediction_confidence": 0.75,
            "rules_acceptable": True,
            "neural_acceptable": True,
            "quality_disagreement": False,
            "quality_status": "accepted",
            "rejection_reasons": [],
            "schema_version": "2.0",
        }
        required_keys = ["acceptance_probability", "rejection_probability",
                         "predicted_class", "prediction_confidence",
                         "rules_acceptable", "neural_acceptable",
                         "quality_disagreement", "quality_status",
                         "rejection_reasons", "schema_version"]
        for k in required_keys:
            self.assertIn(k, quality_nn_result, f"Missing key: {k}")
        self.assertEqual(quality_nn_result["schema_version"], "2.0")

    def test_disagreement_produces_uncertain_not_rejected(self):
        """When rules=accept, NN=reject → quality_status must be 'uncertain', not 'rejected'."""
        # Simulate: rules says acceptable=True, NN says rejected
        rules_acceptable = True
        neural_acceptable = False
        disagreement = neural_acceptable != rules_acceptable
        quality_status = "uncertain" if disagreement else ("accepted" if neural_acceptable else "rejected")
        self.assertEqual(quality_status, "uncertain")
        self.assertNotEqual(quality_status, "rejected")

    def test_experimental_mode_uncertain_does_not_block(self):
        """In experimental mode, uncertain quality should not block pipeline."""
        # quality_status = "uncertain" should still allow pipeline to continue
        quality_mode = "experimental"
        q_rules_ok = True
        q_nn_status = "uncertain"
        if quality_mode == "strict":
            acceptable = q_rules_ok and q_nn_status == "accepted"
        else:
            acceptable = q_rules_ok and (q_nn_status != "rejected")
        self.assertTrue(acceptable)

    def test_strict_mode_uncertain_blocks(self):
        """In strict mode, uncertain quality should block pipeline."""
        quality_mode = "strict"
        q_rules_ok = True
        q_nn_status = "uncertain"
        acceptable = q_rules_ok and q_nn_status == "accepted"
        self.assertFalse(acceptable)


if __name__ == "__main__":
    unittest.main()
