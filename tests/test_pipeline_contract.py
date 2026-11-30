"""Tests: PipelineResult dataclass contract."""
import sys
import unittest
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dentaia_pipeline.pipeline import PipelineResult


class TestPipelineResultContract(unittest.TestCase):

    def test_required_fields_present(self):
        required = {
            "image_width", "image_height", "quality_rules", "quality_nn",
            "quality_acceptable", "tooth_instances", "detect_instances",
            "lesion_mask", "lesion_findings", "spatial_associations", "fdi_assignments",
            "depth", "growth_summary", "partial_result", "errors",
            "processing_time_ms", "academic_disclaimer",
        }
        actual = {f.name for f in fields(PipelineResult)}
        self.assertEqual(required, actual)

    def test_default_construction(self):
        r = PipelineResult(image_width=512, image_height=512)
        self.assertEqual(r.image_width, 512)
        self.assertFalse(r.partial_result)
        self.assertEqual(r.errors, {})
        self.assertEqual(r.tooth_instances, [])
        self.assertIsNone(r.depth)

    def test_partial_result_flag(self):
        r = PipelineResult(image_width=100, image_height=100)
        r.errors["dentatoothseg"] = "checkpoint missing"
        r.partial_result = True
        self.assertTrue(r.partial_result)
        self.assertIn("dentatoothseg", r.errors)

    def test_disclaimer_present(self):
        r = PipelineResult(image_width=1, image_height=1)
        self.assertIn("Academic prototype", r.academic_disclaimer)
        self.assertIn("clinical", r.academic_disclaimer.lower())


class TestPipelineInputValidation(unittest.TestCase):

    def _get_pipeline(self):
        from dentaia_pipeline.pipeline import DentaiaPipeline
        return DentaiaPipeline()

    def test_none_input_raises(self):
        p = self._get_pipeline()
        with self.assertRaises((ValueError, TypeError, AttributeError)):
            p.run(None)

    def test_wrong_ndim_raises(self):
        import numpy as np
        p = self._get_pipeline()
        with self.assertRaises(ValueError):
            p.run(np.zeros((64, 64), dtype=np.uint8))

    def test_too_small_raises(self):
        import numpy as np
        p = self._get_pipeline()
        with self.assertRaises(ValueError):
            p.run(np.zeros((4, 4, 3), dtype=np.uint8))

    def test_valid_input_returns_result(self):
        import numpy as np
        from dentaia_pipeline.pipeline import PipelineResult
        p = self._get_pipeline()
        result = p.run(np.zeros((64, 64, 3), dtype=np.uint8), include_depth=False)
        self.assertIsInstance(result, PipelineResult)


if __name__ == "__main__":
    unittest.main()
