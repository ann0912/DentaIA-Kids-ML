import importlib.util
import sys
from pathlib import Path
import tomllib
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from dentatoothseg.metrics import instance_overlap, mask_ap


class MetricTests(unittest.TestCase):
    def test_perfect_and_duplicate(self):
        mask = torch.ones((1,4,4),dtype=torch.uint8)
        result = instance_overlap(mask,torch.tensor([0.9]),mask)
        self.assertEqual(result["instance_dice"],1)
        self.assertEqual(result["instance_iou"],1)
        result = instance_overlap(mask.repeat(2,1,1),torch.tensor([0.9,0.8]),mask)
        self.assertEqual(result["fp"],1)
        self.assertEqual(result["instance_dice"],0.5)

    def test_empty_and_missing(self):
        empty = torch.zeros((0,4,4),dtype=torch.uint8)
        mask = torch.ones((1,4,4),dtype=torch.uint8)
        self.assertIsNone(instance_overlap(empty,torch.empty(0),empty)["instance_iou"])
        self.assertEqual(instance_overlap(empty,torch.empty(0),mask)["fn"],1)
        self.assertEqual(instance_overlap(mask,torch.tensor([0.9]),empty)["fp"],1)

    def test_partial(self):
        truth = torch.ones((1,4,4),dtype=torch.uint8)
        predicted = truth.clone()
        predicted[:,:,2:] = 0
        result = instance_overlap(predicted,torch.tensor([0.9]),truth)
        self.assertEqual(result["instance_iou"],0.5)
        self.assertAlmostEqual(result["instance_dice"],2/3)

    def test_training_proposal(self):
        with open("configs/train_initial.toml","rb") as stream:
            config = tomllib.load(stream)
        self.assertEqual(config["model"]["architecture"],"maskrcnn_resnet50_fpn")
        self.assertEqual(config["training"]["batch_size"],1)
        self.assertFalse(config["recovery"]["overwrite"])

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "Requires pycocotools")
    def test_ap_perfect_and_empty(self):
        segmentation = {"size":[4,4],"counts":[0,16]}
        ground_truth = {"images":[{"id":1,"width":4,"height":4}],
                        "categories":[{"id":1,"name":"tooth"}],
                        "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,4,4],
                                        "area":16,"iscrowd":0,"segmentation":segmentation}]}
        from pycocotools import mask as api
        encoded = api.frPyObjects(segmentation,4,4)
        result = mask_ap(ground_truth,[{"image_id":1,"category_id":1,"score":1.0,"segmentation":encoded}])
        self.assertAlmostEqual(result["mask_ap"],1.0)
        self.assertEqual(mask_ap(ground_truth,[])["mask_ap"],0.0)
