import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from PIL import Image
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from dentatoothseg.data.coco import CocoDataset, decode, model_target, collate_instances
from audit_dataset import audit


class CocoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="tests")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        Image.new("RGB", (8, 8)).save(self.root / "image.png")
        self.data = {
            "images": [{"id": 1, "file_name": "image.png", "width": 8, "height": 8,
                        "patient_id": "pseudo-1", "view": "frontal"}],
            "categories": [{"id": 7, "name": "tooth"}],
            "annotations": [{"id": 2, "image_id": 1, "category_id": 7, "bbox": [1,1,2,2],
                             "fdi": 51, "segmentation": {"size": [8,8], "counts": [9,2,6,2,45]}}],
        }

    def dataset(self, data=None):
        path = self.root / "instances.json"
        path.write_text(json.dumps(self.data if data is None else data))
        return CocoDataset(self.root, path)

    def test_instances_metadata_and_transform(self):
        second = copy.deepcopy(self.data["annotations"][0])
        second.update(id=3, fdi=52)
        self.data["annotations"].append(second)
        dataset = self.dataset()
        image, target = dataset[0]
        self.assertEqual(target["masks"].shape, (2,8,8))
        self.assertEqual(target["masks"].sum().item(), 8)
        self.assertEqual(dataset.metadata(0)["annotations"][0]["fdi"], 51)
        images, targets = collate_instances([(image,target)])
        transform = GeneralizedRCNNTransform(16,16,[0,0,0],[1,1,1])
        transformed, result = transform(images,[model_target(targets[0])])
        self.assertEqual(result[0]["masks"].shape,(2,16,16))
        self.assertEqual(result[0]["boxes"][0].tolist(),[2,2,6,6])
        self.assertEqual(result[0]["masks"][0,2:6,2:6].sum().item(),16)

    def test_empty(self):
        self.data["annotations"] = []
        image, target = self.dataset()[0]
        self.assertEqual(target["masks"].shape,(0,8,8))
        self.assertEqual(target["boxes"].shape,(0,4))

    def test_invalid_schema(self):
        for field, value in [
            ("id",True), ("image_id",99), ("category_id",8), ("bbox",[0,0,-1,2]),
            ("segmentation",[]), ("segmentation",[[0,0,1]]),
            ("segmentation",[[0,0,1,1,2,2]]),
            ("segmentation",{"size":[7,8],"counts":[56]}),
            ("segmentation",{"size":[8,8],"counts":[63]}),
            ("segmentation",{"size":[8,8],"counts":"!"}),
        ]:
            with self.subTest(field=field,value=value):
                data=copy.deepcopy(self.data)
                data["annotations"][0][field]=value
                with self.assertRaises(ValueError):
                    self.dataset(data)
        for collection in ("images","annotations","categories"):
            data=copy.deepcopy(self.data)
            data[collection].append(copy.deepcopy(data[collection][0]))
            with self.assertRaises(ValueError):
                self.dataset(data)

    def test_invalid_pixels(self):
        for mode, size in (("L",(8,8)),("RGB",(9,8))):
            Image.new(mode,size).save(self.root/"image.png")
            with self.assertRaises(ValueError):
                self.dataset()[0]
        (self.root/"image.png").write_bytes(b"corrupt")
        with self.assertRaises(OSError):
            self.dataset()[0]

    def test_empty_mask_and_area(self):
        self.data["annotations"][0]["segmentation"]["counts"]=[64]
        with self.assertRaisesRegex(ValueError,"Empty mask"):
            self.dataset()[0]
        self.data["annotations"][0]["segmentation"]["counts"]=[9,2,6,2,45]
        self.data["annotations"][0]["area"]=50
        with self.assertRaisesRegex(ValueError,"area"):
            self.dataset()[0]

    def test_audit(self):
        self.dataset()
        report=audit(self.root,self.root/"instances.json")
        self.assertEqual(report["status"],"passed")
        self.assertEqual(report["identifiable_patients"],1)
        (self.root/"image.png").write_bytes(b"broken")
        report=audit(self.root,self.root/"instances.json")
        self.assertEqual(report["corrupt_images"],1)
        self.assertNotEqual(report["status"],"passed")

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "Requires authorized pycocotools installation")
    def test_official_polygon_and_compressed_rle(self):
        import numpy as np
        from pycocotools import mask as api
        expected=decode({"size":[8,8],"counts":[9,2,6,2,45]},8,8)
        encoded=api.encode(np.asfortranarray(expected.numpy()))
        encoded["counts"]=encoded["counts"].decode("ascii")
        self.assertTrue(torch.equal(decode(encoded,8,8),expected))
        self.assertTrue(torch.equal(decode([[1,1,3,1,3,3,1,3]],8,8),expected))
        self.data["annotations"][0]["segmentation"]=encoded
        self.dataset()[0]
        self.data["annotations"][0]["segmentation"]=[[1,1,3,1,3,3,1,3]]
        self.dataset()[0]
