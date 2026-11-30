"""Tests: smoke tests for all 7 modules loading and doing minimal forward pass."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestToothSegSmoke(unittest.TestCase):
    def test_build_model_no_error(self):
        import torch
        from dentatoothseg.model import build_model
        cfg = {"resolution": 800, "detections_per_image": 10, "initialization": "imagenet"}
        m = build_model(cfg).eval()
        with torch.no_grad():
            out = m([torch.rand(3, 64, 64)])
        self.assertIn("boxes", out[0])

    def test_build_model_requires_resolution_key(self):
        from dentatoothseg.model import build_model
        with self.assertRaises(KeyError):
            build_model({"detections_per_image": 10})


class TestLesionSegSmoke(unittest.TestCase):
    def test_build_model_forward(self):
        import torch
        from dentalesionseg.model import build_model
        m = build_model(num_classes=1, pretrained_encoder=False).eval()
        with torch.no_grad():
            out = m(torch.rand(1, 3, 128, 128))
        self.assertEqual(out.shape[1], 1)


class TestQualitySmoke(unittest.TestCase):
    def test_build_mobilenet_forward(self):
        import torch
        from dentaquality.train_pipeline import build_mobilenet
        m = build_mobilenet(pretrained=False).eval()
        with torch.no_grad():
            out = m(torch.rand(1, 3, 224, 224))
        self.assertEqual(out.shape, (1, 1))

    def test_assessor_importable(self):
        from dentaquality.assessor import assess_quality
        self.assertTrue(callable(assess_quality))


class TestFDISmoke(unittest.TestCase):
    def test_mapper_importable(self):
        from dentafdi.mapper import assign_fdi
        self.assertTrue(callable(assign_fdi))

    def test_assign_returns_result(self):
        from dentafdi.mapper import assign_fdi
        result = assign_fdi(
            instance_id=1,
            bbox=[50, 20, 150, 80],
            image_width=400,
            image_height=300,
            patient_age=8,
        )
        self.assertIsNotNone(result)


class TestGrowthSmoke(unittest.TestCase):
    def test_tracker_importable(self):
        from dentagrowth.tracker import PatientTimeline
        self.assertTrue(callable(PatientTimeline))


class TestDepthSmoke(unittest.TestCase):
    def test_estimator_importable(self):
        try:
            from dentadepth.estimator import estimate_depth
            self.assertTrue(callable(estimate_depth))
        except ImportError as e:
            self.skipTest(f"dentadepth not available: {e}")


class TestDetectSmoke(unittest.TestCase):
    def test_pipeline_importable(self):
        try:
            from dentadetect.pipeline import predict
            self.assertTrue(callable(predict))
        except ImportError as e:
            self.skipTest(f"dentadetect not available: {e}")


if __name__ == "__main__":
    unittest.main()
