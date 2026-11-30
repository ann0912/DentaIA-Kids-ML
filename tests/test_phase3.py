import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
from pycocotools import mask as api
from dentatoothseg.data.converter import convert_records,validate_polygon,write_conversion
from dentatoothseg.data.splits import make_splits,validate_splits
from dentatoothseg.artifacts import write_json
from dentatoothseg.config import load_experiment
from dentatoothseg.checkpoint import save_experiment,load_experiment as restore
from dentatoothseg.pipeline import prediction_contract

class Phase3(unittest.TestCase):
    def record(self):
        return {"file_name":"fixture.png","width":8,"height":8,"patient_id":"p1","view":"Center",
                "sha256":"fixture","annotation_sha256":"annotation",
                "annotation":{"annotation_count":1,"teeth":[{"appearance_idx":1,"FDI_NUM":"51",
                    "contour_count":1,"contours":[[[1,1],[3,1],[3,3],[1,3]]],"pixel_area":5,
                    "x_min":1,"y_min":1,"x_max":3,"y_max":3}]}}

    def test_conversion_raster_and_reproducibility(self):
        result=convert_records([self.record()],{"synthetic":True})
        self.assertEqual(result,convert_records([self.record()],{"synthetic":True}))
        ann=result["annotations"][0]
        self.assertEqual(ann["area"],4)
        self.assertEqual(ann["bbox"],[1,1,2,2])
        self.assertEqual(ann["fdi"],"51")
        self.assertEqual(api.decode(ann["segmentation"]).sum(),4)
        self.assertEqual(len(result["info"]["anomalies"]),1)

    def test_invalid_contours(self):
        for polygon in ([[0,0],[2,2],[0,2],[2,0]],[[0,0],[1,1],[2,2]],[[0,0],[9,0],[0,2]]):
            with self.assertRaises(ValueError):
                validate_polygon(polygon,8,8)

    def test_partitions_and_leakage(self):
        document={"images":[{"id":i,"patient_id":f"p{i//2}","sha256":str(i)} for i in range(10)],
                  "annotations":[]}
        parts,manifest=make_splits(document)
        self.assertEqual((parts,manifest),make_splits(document))
        self.assertTrue(validate_splits(parts))
        assigned=make_splits(document,official=manifest["assignments"])
        self.assertEqual(assigned[0],parts)
        bad=copy.deepcopy(parts)
        bad["test"]["images"].append(copy.deepcopy(bad["train"]["images"][0]))
        with self.assertRaises(ValueError):
            validate_splits(bad)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir="tests") as directory:
            path=Path(directory)/"artifact.json"
            write_conversion(path,[self.record()],{})
            original=path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_json(path,{})
            self.assertEqual(original,path.read_bytes())

    def test_configuration(self):
        config=load_experiment("configs/integration.toml")
        self.assertEqual(config["epochs"],1)
        with tempfile.TemporaryDirectory(dir="tests") as directory:
            path=Path(directory)/"bad.toml"
            text=Path("configs/integration.toml").read_text()
            path.write_text(text.replace("workers = 0","workers = 2"))
            with self.assertRaises(ValueError):
                load_experiment(path)

    def test_checkpoint_resume_equivalence(self):
        torch.manual_seed(42)
        model=torch.nn.Linear(2,1)
        optimizer=torch.optim.SGD(model.parameters(),lr=0.1,momentum=0.9)
        scaler=torch.amp.GradScaler("cuda",enabled=False)
        generator=torch.Generator().manual_seed(42)
        config={"dataset":"synthetic","run_id":"test","output":"unused"}
        def step():
            optimizer.zero_grad()
            loss=model(torch.rand(2,2)).square().sum()
            loss.backward()
            optimizer.step()
        step()
        with tempfile.TemporaryDirectory(dir="tests") as directory:
            path=Path(directory)/"checkpoint.pt"
            save_experiment(path,model,optimizer,config,0,1,1,scaler,generator)
            step()
            expected={k:v.clone() for k,v in model.state_dict().items()}
            restore(path,model,optimizer,config,scaler,generator)
            step()
            for key,value in model.state_dict().items():
                self.assertTrue(torch.equal(value,expected[key]))
            with self.assertRaises(FileExistsError):
                save_experiment(path,model,optimizer,config,0,2,2,scaler,generator)

    def test_inference_contract(self):
        prediction={"boxes":torch.tensor([[0.,0.,2.,2.]]),"scores":torch.tensor([0.8]),
                    "masks":torch.ones(1,1,4,4)}
        output=prediction_contract(prediction,1,4,4,"run","hash")
        self.assertEqual(output["schema_version"],"1.0")
        self.assertIsNone(output["instances"][0]["fdi"])
        self.assertEqual(output["instances"][0]["review_status"],"pending_professional_review")
        self.assertEqual(api.decode(output["instances"][0]["mask"]).sum(),16)
