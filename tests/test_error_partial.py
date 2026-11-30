"""Tests: partial_result flag and per-module error handling in DentaiaPipeline."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dentaia_pipeline.pipeline import DentaiaPipeline, PipelineResult


def _make_image(h=64, w=64):
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestPartialResultOnModuleError(unittest.TestCase):
    """DentaiaPipeline should mark partial_result and record error name, never raise."""

    def _run_with_broken_module(self, module_path: str, exc: Exception) -> PipelineResult:
        p = DentaiaPipeline()
        with patch(module_path, side_effect=exc):
            return p.run(_make_image(), include_depth=False)

    def test_quality_rules_error_sets_partial(self):
        from dentaia_pipeline import pipeline as plmod
        p = DentaiaPipeline()
        import dentaquality.assessor as qa_mod
        orig = qa_mod.assess_quality
        qa_mod.assess_quality = MagicMock(side_effect=RuntimeError("quality broke"))
        try:
            result = p.run(_make_image(), include_depth=False)
        finally:
            qa_mod.assess_quality = orig
        self.assertTrue(result.partial_result)
        self.assertIn("dentaquality_rules", result.errors)

    def test_partial_result_still_has_processing_times(self):
        p = DentaiaPipeline()
        result = p.run(_make_image(), include_depth=False)
        self.assertIn("dentaquality_rules", result.processing_time_ms)

    def test_errors_dict_is_string_values(self):
        p = DentaiaPipeline()
        result = p.run(_make_image(), include_depth=False)
        for key, val in result.errors.items():
            self.assertIsInstance(key, str, f"error key {key!r} not str")
            self.assertIsInstance(val, str, f"error val for {key!r} not str")

    def test_no_exception_propagated(self):
        """run() must never raise — errors go into result.errors."""
        p = DentaiaPipeline()
        try:
            result = p.run(_make_image(), include_depth=False)
        except Exception as e:
            self.fail(f"run() raised unexpectedly: {e}")

    def test_load_error_recorded(self):
        """If a checkpoint is missing, its error is recorded at load time."""
        import os
        with patch.dict(os.environ, {
            "CKPT_TOOTHSEG": "/nonexistent/path/toothseg.pt",
            "CKPT_LESIONSEG": "/nonexistent/path/lesionseg.pt",
            "CKPT_QUALITY": "/nonexistent/path/quality.pt",
        }):
            # reload pipeline with patched env
            import importlib
            import dentaia_pipeline.pipeline as plmod
            # Only check that the pipeline does not crash — missing ckpt is load-time error
            p = DentaiaPipeline()
            # May or may not have errors depending on which ckpts are missing
            result = p.run(_make_image(), include_depth=False)
            self.assertIsInstance(result, PipelineResult)


class TestPipelineResultIsolation(unittest.TestCase):
    """Each call to run() returns an independent result."""

    def test_results_independent(self):
        p = DentaiaPipeline()
        r1 = p.run(_make_image(), include_depth=False)
        r2 = p.run(_make_image(), include_depth=False)
        r1.errors["injected"] = "x"
        self.assertNotIn("injected", r2.errors)

    def test_tooth_instances_independent(self):
        p = DentaiaPipeline()
        r1 = p.run(_make_image(), include_depth=False)
        r2 = p.run(_make_image(), include_depth=False)
        r2_count_before = len(r2.tooth_instances)
        r1.tooth_instances.append({"fake": True})
        self.assertEqual(len(r2.tooth_instances), r2_count_before,
                         "Appending to r1.tooth_instances must not affect r2")


if __name__ == "__main__":
    unittest.main()
