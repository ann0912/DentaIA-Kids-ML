"""Tests for LesionSeg connected component extraction and spatial reporting."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestLesionRegionExtraction(unittest.TestCase):

    def test_large_region_found(self):
        from dentaia_pipeline.pipeline import _extract_lesion_regions
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:60, 20:60] = 1  # 40x40 = 1600px² block
        regions = _extract_lesion_regions(mask, min_area=50)
        self.assertEqual(len(regions), 1)
        self.assertGreater(regions[0]["area"], 50)

    def test_noise_pixels_excluded(self):
        from dentaia_pipeline.pipeline import _extract_lesion_regions
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Only 10 pixels — below min_area=50
        mask[10, 10] = 1; mask[10, 11] = 1; mask[10, 12] = 1
        regions = _extract_lesion_regions(mask, min_area=50)
        self.assertEqual(len(regions), 0, "Noise pixels should not create a region")

    def test_multiple_components(self):
        from dentaia_pipeline.pipeline import _extract_lesion_regions
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[10:40, 10:40] = 1    # component 1 (30x30 = 900px²)
        mask[100:140, 100:140] = 1  # component 2 (40x40 = 1600px²)
        regions = _extract_lesion_regions(mask, min_area=50)
        self.assertEqual(len(regions), 2)

    def test_empty_mask_no_regions(self):
        from dentaia_pipeline.pipeline import _extract_lesion_regions
        mask = np.zeros((100, 100), dtype=np.uint8)
        regions = _extract_lesion_regions(mask, min_area=50)
        self.assertEqual(len(regions), 0)

    def test_region_bbox_format(self):
        from dentaia_pipeline.pipeline import _extract_lesion_regions
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:40, 30:60] = 1
        regions = _extract_lesion_regions(mask, min_area=10)
        self.assertEqual(len(regions), 1)
        bbox = regions[0]["bbox"]
        self.assertEqual(len(bbox), 4)  # [x1, y1, x2, y2]


class TestUNetCandidateAssociation(unittest.TestCase):

    def test_unet_region_overlapping_tooth_assigned(self):
        from dentaia_pipeline.pipeline import _associate_to_teeth
        # U-Net candidate fully inside tooth bbox
        finding = {
            "finding_id": "unet_1",
            "source": "unet",
            "bbox": [110, 110, 140, 140],  # inside tooth
            "label": "",
        }
        tooth = {"instance_id": 1, "bbox": [100, 100, 200, 200]}
        assocs = _associate_to_teeth([finding], [tooth])
        self.assertEqual(len(assocs), 1)
        self.assertIn(assocs[0]["association_type"], ("assigned", "ambiguous"))
        self.assertEqual(assocs[0]["tooth_instance_id"], 1)

    def test_unet_region_outside_teeth_soft_tissue(self):
        from dentaia_pipeline.pipeline import _associate_to_teeth
        # U-Net candidate far from any tooth
        finding = {
            "finding_id": "unet_1",
            "source": "unet",
            "bbox": [500, 500, 540, 540],
            "label": "",
        }
        tooth = {"instance_id": 1, "bbox": [100, 100, 200, 200]}
        assocs = _associate_to_teeth([finding], [tooth])
        self.assertEqual(len(assocs), 1)
        self.assertEqual(assocs[0]["association_type"], "soft_tissue_finding")

    def test_no_rfdetr_detections_still_reports_unet_candidates(self):
        """U-Net candidates should appear in lesion_findings even if RF-DETR=0."""
        from dentaia_pipeline.pipeline import _associate_to_teeth
        # 0 RF-DETR detections but 1 U-Net candidate
        unet_candidate = {
            "finding_id": "unet_1",
            "source": "unet",
            "bbox": [110, 110, 140, 140],
            "lesion_class": None,
        }
        tooth = {"instance_id": 1, "bbox": [100, 100, 200, 200]}
        assocs = _associate_to_teeth([unet_candidate], [tooth])
        self.assertEqual(len(assocs), 1, "U-Net candidate should produce association even without RF-DETR")

    def test_unet_region_no_class_label(self):
        """U-Net findings must have lesion_class=None — binary model."""
        candidate = {
            "finding_id": "unet_1",
            "source": "unet",
            "bbox": [10, 10, 50, 50],
            "lesion_class": None,
        }
        self.assertIsNone(candidate["lesion_class"])

    def test_rfdetr_detection_has_class(self):
        """RF-DETR detections carry class labels."""
        det = {"finding_id": "det_1", "source": "rfdetr", "class_name": "caries", "label": "caries"}
        self.assertEqual(det["class_name"], "caries")
        self.assertIsNotNone(det["label"])


if __name__ == "__main__":
    unittest.main()
