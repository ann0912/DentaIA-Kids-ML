"""Tests: spatial association (detection→tooth IoU+containment linking)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dentaia_pipeline.pipeline import _box_iou, _box_containment, _associate_to_teeth

# Backward-compatible alias used throughout this test file
_associate_detections = _associate_to_teeth


class TestBoxIoU(unittest.TestCase):

    def test_identical_boxes(self):
        self.assertAlmostEqual(_box_iou([0,0,10,10], [0,0,10,10]), 1.0)

    def test_no_overlap(self):
        self.assertEqual(_box_iou([0,0,5,5], [10,10,20,20]), 0.0)

    def test_partial_overlap(self):
        iou = _box_iou([0,0,10,10], [5,5,15,15])
        self.assertGreater(iou, 0.0)
        self.assertLess(iou, 1.0)

    def test_containment(self):
        # Small box fully inside big box — IoU = small_area / big_area
        iou = _box_iou([2,2,8,8], [0,0,10,10])
        self.assertAlmostEqual(iou, 36 / 100, places=5)


class TestBoxContainment(unittest.TestCase):

    def test_fully_contained(self):
        cont = _box_containment([2,2,8,8], [0,0,10,10])
        self.assertAlmostEqual(cont, 1.0)

    def test_no_overlap(self):
        self.assertEqual(_box_containment([0,0,5,5], [100,100,200,200]), 0.0)

    def test_partial(self):
        # det=[0,0,10,10], tooth=[5,5,15,15]: inter=[5,5,10,10]=25, det_area=100
        cont = _box_containment([0,0,10,10], [5,5,15,15])
        self.assertAlmostEqual(cont, 25/100, places=5)


class TestSpatialAssociation(unittest.TestCase):

    def _make_det(self, instance_id, bbox, label="caries"):
        return {"instance_id": instance_id, "finding_id": instance_id, "bbox": bbox, "label": label, "source": "rfdetr"}

    def _make_tooth(self, instance_id, bbox):
        return {"instance_id": instance_id, "bbox": bbox}

    def test_overlapping_boxes_get_assigned(self):
        dets = [self._make_det(1, [0, 0, 10, 10])]
        teeth = [self._make_tooth(1, [5, 5, 15, 15])]
        assoc = _associate_detections(dets, teeth, iou_thresh=0.05)
        self.assertEqual(len(assoc), 1)
        self.assertEqual(assoc[0]["finding_id"], 1)
        self.assertEqual(assoc[0]["tooth_instance_id"], 1)

    def test_non_overlapping_boxes_not_assigned(self):
        """Fully non-overlapping → unassigned (entry present, tooth_instance_id=None)."""
        dets = [self._make_det(1, [0, 0, 5, 5])]
        teeth = [self._make_tooth(1, [100, 100, 200, 200])]
        assoc = _associate_detections(dets, teeth, iou_thresh=0.1)
        self.assertEqual(len(assoc), 1)
        self.assertEqual(assoc[0]["association_type"], "unassigned")
        self.assertIsNone(assoc[0]["tooth_instance_id"])

    def test_best_tooth_selected(self):
        """Detection should be assigned to the tooth with highest iou+containment score."""
        dets = [self._make_det(1, [0, 0, 10, 10])]
        teeth = [
            self._make_tooth(1, [0, 0, 10, 10]),    # perfect overlap
            self._make_tooth(2, [5, 5, 15, 15]),     # partial overlap
        ]
        assoc = _associate_detections(dets, teeth, iou_thresh=0.1)
        self.assertEqual(len(assoc), 1)
        self.assertEqual(assoc[0]["tooth_instance_id"], 1)

    def test_below_threshold_not_assigned(self):
        """IoU and containment both below threshold → unassigned."""
        dets = [self._make_det(1, [0, 0, 10, 10])]
        teeth = [self._make_tooth(1, [9, 9, 20, 20])]
        assoc = _associate_detections(dets, teeth, iou_thresh=0.5, contain_thresh=0.5)
        self.assertEqual(len(assoc), 1)
        self.assertEqual(assoc[0]["association_type"], "unassigned")

    def test_empty_inputs(self):
        self.assertEqual(_associate_detections([], [], iou_thresh=0.1), [])
        # No teeth → unassigned entry
        assoc = _associate_detections([self._make_det(1,[0,0,5,5])], [], iou_thresh=0.1)
        self.assertEqual(len(assoc), 1)
        self.assertEqual(assoc[0]["association_type"], "unassigned")

    def test_containment_associates_small_lesion(self):
        """Small lesion fully inside large tooth: IoU low but containment=1 → assigned."""
        # small det=2×2 fully inside tooth=100×100
        dets = [self._make_det(1, [10, 10, 12, 12])]
        teeth = [self._make_tooth(1, [0, 0, 100, 100])]
        assoc = _associate_detections(dets, teeth, iou_thresh=0.1, contain_thresh=0.5)
        self.assertEqual(assoc[0]["association_type"], "assigned")
        self.assertEqual(assoc[0]["tooth_instance_id"], 1)
        self.assertAlmostEqual(assoc[0]["containment"], 1.0)

    def test_no_tooth_assoc_classes(self):
        """Ulcer, gingivitis, missing_teeth → not_applicable regardless of overlap."""
        for label in ["ulcer", "gingivitis", "missing_teeth"]:
            dets = [self._make_det(1, [0, 0, 10, 10], label=label)]
            teeth = [self._make_tooth(1, [0, 0, 10, 10])]
            assoc = _associate_detections(dets, teeth)
            self.assertEqual(assoc[0]["association_type"], "not_applicable", f"failed for {label}")
            self.assertIsNone(assoc[0]["tooth_instance_id"])


if __name__ == "__main__":
    unittest.main()
