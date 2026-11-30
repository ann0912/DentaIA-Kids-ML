"""Synthetic unit tests for all DentaIA Kids modules."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch


# ─── DentaToothSeg ────────────────────────────────────────────────────────────

class TestDentaToothSegModel(unittest.TestCase):
    def test_build_and_forward_cpu(self):
        from dentatoothseg.model import build_model
        model = build_model({"resolution": 64, "detections_per_image": 10})
        model.eval()
        with torch.inference_mode():
            out = model([torch.rand(3, 64, 64)])
        self.assertIn("boxes", out[0])
        self.assertIn("masks", out[0])

    def test_model_train_after_eval(self):
        """model.eval() inside early-stopping check must not bleed into next training step."""
        from dentatoothseg.model import build_model
        model = build_model({"resolution": 64, "detections_per_image": 10})
        model.train()
        tgt = {"boxes": torch.tensor([[0., 0., 10., 10.]]),
               "labels": torch.tensor([1], dtype=torch.long),
               "masks": torch.zeros((1, 64, 64), dtype=torch.uint8)}
        tgt["masks"][0, 2:8, 2:8] = 1
        # simulate early-stopping evaluate() leaving model in eval mode
        model.eval()
        # fix: caller must call model.train() after evaluate()
        model.train()
        losses = model([torch.rand(3, 64, 64)], [tgt])
        self.assertIsInstance(losses, dict, "model must return loss dict in train mode")


# ─── DentaLesionSeg ───────────────────────────────────────────────────────────

class TestDentaLesionSeg(unittest.TestCase):
    def test_model_forward(self):
        from dentalesionseg.model import build_model
        model = build_model(num_classes=1)
        model.eval()
        with torch.inference_mode():
            out = model(torch.rand(1, 3, 64, 64))
        self.assertEqual(out.shape, (1, 1, 64, 64))

    def test_predict_blocked(self):
        from dentalesionseg.pipeline import predict, LesionStatus
        image = torch.rand(3, 64, 64)
        result = predict(image, image_id=1, run_id="test")
        self.assertTrue(result.blocked)
        self.assertIsNotNone(result.blocked_reason)

    def test_predict_contract_fields(self):
        from dentalesionseg.pipeline import predict
        image = torch.rand(3, 64, 64)
        result = predict(image, image_id="img1", run_id="run1")
        self.assertEqual(result.schema_version, "1.0")
        self.assertEqual(result.image_width, 64)
        self.assertEqual(result.image_height, 64)


# ─── DentaQuality ─────────────────────────────────────────────────────────────

class TestDentaQuality(unittest.TestCase):
    def test_sharp_bright_image(self):
        from dentaquality.assessor import assess_quality
        rng = np.random.default_rng(0)
        img = rng.integers(80, 180, (64, 64, 3), dtype=np.uint8)
        result = assess_quality(img, image_id=1, run_id="test")
        self.assertEqual(result.image_width, 64)
        self.assertIsInstance(result.quality_score, float)
        self.assertGreaterEqual(result.quality_score, 0.0)
        self.assertLessEqual(result.quality_score, 1.0)

    def test_dark_image_flagged(self):
        from dentaquality.assessor import assess_quality
        img = np.full((32, 32, 3), 10, dtype=np.uint8)
        result = assess_quality(img)
        self.assertIn("underexposed", result.issues)
        self.assertFalse(result.acceptable)

    def test_overexposed_flagged(self):
        from dentaquality.assessor import assess_quality
        img = np.full((32, 32, 3), 250, dtype=np.uint8)
        result = assess_quality(img)
        self.assertIn("overexposed", result.issues)

    def test_pil_input(self):
        from dentaquality.assessor import assess_quality
        from PIL import Image
        img = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
        result = assess_quality(img)
        self.assertEqual(result.image_width, 32)


# ─── DentaDetect ──────────────────────────────────────────────────────────────

class TestDentaDetect(unittest.TestCase):
    def test_class_names(self):
        from dentadetect.model import CLASS_NAMES, NUM_CLASSES
        self.assertEqual(len(CLASS_NAMES), NUM_CLASSES)
        self.assertIn(1, CLASS_NAMES)
        self.assertEqual(CLASS_NAMES[1], "caries")

    @unittest.skipUnless(
        Path("runs/dentadetect/pretrained/checkpoint_best_ema.pth").exists(),
        "DentaDetect checkpoint absent — skip in CI",
    )
    def test_build_model_loads(self):
        from dentadetect.model import build_model
        model = build_model()
        self.assertIsNotNone(model)

    @unittest.skipUnless(
        Path("runs/dentadetect/pretrained/checkpoint_best_ema.pth").exists(),
        "DentaDetect checkpoint absent — skip in CI",
    )
    def test_predict_contract(self):
        from dentadetect.pipeline import predict, DetectResult
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        result = predict(img, image_id="t1", run_id="test")
        self.assertIsInstance(result, DetectResult)
        self.assertEqual(result.schema_version, "1.0")
        self.assertFalse(result.blocked)
        self.assertEqual(result.review_status, "pending_professional_review")
        self.assertFalse(result.clinical_validation)
        self.assertIsInstance(result.instances, list)
        self.assertIsInstance(result.inference_time_ms, float)


# ─── DentaFDI Kids ────────────────────────────────────────────────────────────

class TestDentaFDI(unittest.TestCase):
    def test_upper_right_permanent(self):
        from dentafdi.mapper import assign_fdi
        result = assign_fdi(1, [5.0, 5.0, 10.0, 10.0], 100, 100,
                            arch_position=0, total_in_arch=5,
                            arch="upper", patient_age=14)
        self.assertEqual(result.dentition, "permanent")
        self.assertEqual(result.quadrant, 1)
        self.assertTrue(len(result.fdi_candidates) > 0)

    def test_mixed_dentition_has_both_candidates(self):
        from dentafdi.mapper import assign_fdi
        result = assign_fdi(2, [60.0, 5.0, 10.0, 10.0], 100, 100,
                            arch_position=2, total_in_arch=5,
                            arch="upper", patient_age=8)
        self.assertEqual(result.dentition, "mixed")
        self.assertGreaterEqual(len(result.fdi_candidates), 1)

    def test_confidence_lower_without_arch_position(self):
        from dentafdi.mapper import assign_fdi
        with_pos = assign_fdi(1, [5.0, 5.0, 10.0, 10.0], 100, 100,
                              arch_position=0, total_in_arch=5, patient_age=10)
        without = assign_fdi(2, [5.0, 5.0, 10.0, 10.0], 100, 100,
                             patient_age=10)
        self.assertGreater(with_pos.confidence, without.confidence)

    def test_review_status(self):
        from dentafdi.mapper import assign_fdi
        result = assign_fdi(1, [5.0, 5.0, 10.0, 10.0], 100, 100)
        self.assertEqual(result.review_status, "pending_professional_review")

    def test_schema_version(self):
        from dentafdi.mapper import assign_fdi
        import dataclasses
        result = assign_fdi(1, [5.0, 5.0, 10.0, 10.0], 100, 100)
        self.assertEqual(result.schema_version, "1.0")
        d = dataclasses.asdict(result)
        self.assertIn("schema_version", d)
        self.assertIn("fdi_candidates", d)

    def test_deciduous_codes_range(self):
        from dentafdi.mapper import DECIDUOUS_FDI
        for q, codes in DECIDUOUS_FDI.items():
            for code in codes:
                self.assertTrue(code.startswith(str(q)))


# ─── DentaGrowth ──────────────────────────────────────────────────────────────

class TestDentaGrowth(unittest.TestCase):
    def _make_timeline(self):
        from dentagrowth.tracker import PatientTimeline
        return PatientTimeline(patient_id="p001")

    def test_update_and_summarize(self):
        from dentagrowth.tracker import update_timeline, summarize_timeline
        tl = self._make_timeline()
        tl = update_timeline(tl, "2026-01-15",
                             [{"fdi": "51", "event_type": "present", "score": 0.9}],
                             run_id="run1")
        summary = summarize_timeline(tl)
        self.assertEqual(summary["patient_id"], "p001")
        self.assertIn("51", summary["present_now"])
        self.assertEqual(summary["total_teeth_tracked"], 1)

    def test_absent_tracking(self):
        from dentagrowth.tracker import update_timeline, summarize_timeline
        tl = self._make_timeline()
        tl = update_timeline(tl, "2026-01-15", [],
                             run_id="run1", absent_fdi_codes=["71", "72"])
        summary = summarize_timeline(tl)
        self.assertIn("71", summary["absent_now"])

    def test_multiple_visits(self):
        from dentagrowth.tracker import update_timeline, summarize_timeline
        tl = self._make_timeline()
        tl = update_timeline(tl, "2026-01-15",
                             [{"fdi": "51", "event_type": "present", "score": 0.9}],
                             run_id="run1")
        tl = update_timeline(tl, "2026-06-15",
                             [{"fdi": "51", "event_type": "absent", "score": None}],
                             run_id="run2")
        summary = summarize_timeline(tl)
        self.assertNotIn("51", summary["present_now"])
        self.assertIn("51", summary["absent_now"])
        self.assertEqual(summary["teeth"]["51"]["visit_count"], 2)

    def test_schema_version(self):
        from dentagrowth.tracker import summarize_timeline
        tl = self._make_timeline()
        summary = summarize_timeline(tl)
        self.assertEqual(summary["schema_version"], "1.0")


# ─── DentaDepth ───────────────────────────────────────────────────────────────

class TestDentaDepth(unittest.TestCase):
    def test_raises_without_weights_explicit_none(self):
        from dentadepth.estimator import estimate_depth, BLOCKED_REASON
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        with self.assertRaises(NotImplementedError) as ctx:
            estimate_depth(img, weights_path="/nonexistent/path")
        self.assertIn("weights", str(ctx.exception).lower())

    def test_blocked_reason_non_empty(self):
        from dentadepth.estimator import BLOCKED_REASON
        self.assertIn("Depth Anything", BLOCKED_REASON)

    @unittest.skipUnless(
        Path("weights/depth_anything_v2_small").exists(),
        "DentaDepth weights absent — skip in CI",
    )
    def test_inference_contract(self):
        from dentadepth.estimator import estimate_depth
        import warnings; warnings.filterwarnings("ignore")
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = estimate_depth(img, image_id="d1", run_id="test")
        self.assertEqual(result["schema_version"], "1.0")
        self.assertEqual(result["note"], "depth_relative_experimental_not_clinical")
        self.assertEqual(result["image_width"], 64)
        self.assertEqual(result["image_height"], 64)
        depth = result["depth_map"]
        self.assertEqual(len(depth), 64)
        self.assertEqual(len(depth[0]), 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
