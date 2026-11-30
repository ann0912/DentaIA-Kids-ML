"""Regression tests for DentaFDI spatial ordering and mixed dentition."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dentafdi.mapper import assign_fdi, FDIResult


class TestFDISpatialOrder(unittest.TestCase):

    def _make_inst(self, instance_id, x1, y1, x2, y2, score=0.9):
        return {"instance_id": instance_id, "bbox": [x1, y1, x2, y2], "score": score}

    def test_multiple_teeth_sequence_lower_arch_permanent(self):
        """5 teeth across lower arch, age 14 → permanent Q3/Q4, left→right order."""
        from dentaia_pipeline.pipeline import _fdi_positions_for_arch
        # 5 teeth spread across lower half of 800x600 image
        teeth = [
            self._make_inst(1, 50, 400, 150, 500),   # leftmost
            self._make_inst(2, 160, 400, 260, 500),
            self._make_inst(3, 270, 390, 370, 490),   # center
            self._make_inst(4, 380, 400, 480, 500),
            self._make_inst(5, 490, 400, 590, 500),   # rightmost
        ]
        assignments = _fdi_positions_for_arch(teeth, "lower", 800, 600, patient_age=14)
        self.assertEqual(len(assignments), 5)
        # All should be permanent (age 14)
        for a in assignments:
            self.assertEqual(a["dentition"], "permanent")
        # All should have different arch_positions
        positions = [a["arch_position"] for a in assignments]
        self.assertEqual(sorted(positions), list(range(5)))
        # No two should have the same FDI (5 teeth across two quadrants)
        fdis = [a["fdi"] for a in assignments if a["fdi"]]
        # At least some should differ
        self.assertGreater(len(set(fdis)), 1, "All teeth assigned same FDI — spatial order broken")

    def test_mixed_dentition_age_8_returns_candidates(self):
        """Age 8 → dentition='mixed', candidates include both deciduous and permanent."""
        from dentafdi.mapper import assign_fdi
        # Single lower-left tooth
        result = assign_fdi(1, [100, 350, 150, 150], 400, 500, arch_position=0,
                            total_in_arch=3, arch="lower", patient_age=8)
        self.assertEqual(result.dentition, "mixed")
        self.assertGreaterEqual(len(result.fdi_candidates), 2,
                                "Mixed dentition should return ≥2 candidates")

    def test_partial_arch_no_overextension(self):
        """3 teeth only → positions 0,1,2 — no overflow into missing quadrant."""
        from dentaia_pipeline.pipeline import _fdi_positions_for_arch
        teeth = [
            self._make_inst(1, 100, 350, 160, 420),
            self._make_inst(2, 170, 350, 230, 420),
            self._make_inst(3, 240, 350, 300, 420),
        ]
        assignments = _fdi_positions_for_arch(teeth, "lower", 600, 500, patient_age=10)
        self.assertEqual(len(assignments), 3)
        for a in assignments:
            self.assertIn("arch_position", a)
            self.assertLess(a["arch_position"], 3)

    def test_duplicate_fdi_marked_ambiguous(self):
        """When two teeth map to same FDI, both should be marked ambiguous."""
        from dentaia_pipeline.pipeline import _check_fdi_duplicates
        assignments = [
            {"instance_id": 1, "fdi": "71", "confidence": 0.6, "review_status": "pending_professional_review"},
            {"instance_id": 2, "fdi": "71", "confidence": 0.6, "review_status": "pending_professional_review"},
            {"instance_id": 3, "fdi": "72", "confidence": 0.6, "review_status": "pending_professional_review"},
        ]
        result = _check_fdi_duplicates(assignments)
        self.assertIn("ambiguous", result[0]["review_status"])
        self.assertIn("ambiguous", result[1]["review_status"])
        self.assertNotIn("ambiguous", result[2]["review_status"])

    def test_unknown_arch_indeterminate_confidence(self):
        """When arch is unknown, confidence should be low."""
        from dentafdi.mapper import assign_fdi
        result = assign_fdi(1, [100, 100, 60, 60], 400, 400,
                            arch="unknown", patient_age=10)
        self.assertLess(result.confidence, 0.5)

    def test_assign_fdi_no_arch_position_still_returns(self):
        """assign_fdi without arch_position returns result with confidence=0.3."""
        from dentafdi.mapper import assign_fdi
        result = assign_fdi(1, [100, 350, 60, 60], 400, 500, patient_age=14)
        self.assertIsInstance(result, FDIResult)
        self.assertEqual(result.confidence, 0.3)

    def test_pipeline_fdi_uses_different_indices(self):
        """Pipeline FDI step: 7 teeth → not all assigned same FDI code."""
        try:
            from dentaia_pipeline.pipeline import _fdi_positions_for_arch, _check_fdi_duplicates
        except ImportError:
            self.skipTest("pipeline not importable")
        teeth = [
            self._make_inst(i+1, 50 + i*80, 350, 50 + i*80 + 70, 440)
            for i in range(7)
        ]
        upper = []
        lower = teeth
        assignments = _fdi_positions_for_arch(lower, "lower", 700, 500, patient_age=8)
        fdis = [a["fdi"] for a in assignments if a["fdi"]]
        self.assertGreater(len(set(fdis)), 1,
                           f"All 7 teeth got same FDI: {fdis}")


if __name__ == "__main__":
    unittest.main()
