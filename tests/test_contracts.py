import copy
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
from dentatoothseg.config import load_config
from dentatoothseg.data.synthetic import sample
from dentatoothseg.data.contracts import validate
from dentatoothseg.data.coco import CocoDataset
import json

class Contracts(unittest.TestCase):
    def test_instances_and_empty(self):
        for empty in (False,True):
            image,target=sample(empty=empty)
            validate(image,target)
            self.assertEqual(len(target["masks"]),0 if empty else 2)

    def test_invalid_contracts(self):
        image,target=sample()
        mutations = [
            ("boxes",torch.tensor([[0.,0.,0.,1.],[1.,1.,2.,2.]])),
            ("labels",torch.tensor([0,1])),
            ("masks",torch.full_like(target["masks"],2)),
            ("masks",target["masks"][:1]),
            ("patient_id",""),
            ("image_id","1"),
        ]
        for key,value in mutations:
            with self.subTest(key=key):
                broken=copy.deepcopy(target)
                broken[key]=value
                with self.assertRaises(ValueError):
                    validate(image,broken)
        for broken in (image[:1],image.double(),image+2):
            with self.assertRaises(ValueError):
                validate(broken,target)

    def test_config(self):
        config=load_config("configs/smoke.toml")
        self.assertEqual(config["batch_size"],1)
        original=Path("configs/smoke.toml").read_text()
        with tempfile.TemporaryDirectory(dir="tests") as directory:
            path=Path(directory)/"bad.toml"
            for text in (original.replace("batch_size = 1","batch_size = 2"),
                         original.replace("resolution = 128","resolution = 0"),
                         original.replace("0.001","nan")):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_orphan_annotation(self):
        with tempfile.TemporaryDirectory(dir="tests") as directory:
            path=Path(directory)/"annotations.json"
            path.write_text(json.dumps({"images":[], "categories":[{"id":1,"name":"tooth"}],
                                        "annotations":[{"id":1,"image_id":99,"category_id":1}]}))
            with self.assertRaises(ValueError):
                CocoDataset(directory,path)

if __name__ == "__main__":
    unittest.main()
