import copy
import hashlib
import json
import random
from dentatoothseg.artifacts import write_json

NAMES = ("train","validation","test")

def validate_splits(documents):
    patients, hashes, identifiers = {}, {}, {}
    for split in NAMES:
        for image in documents[split]["images"]:
            patient = image.get("patient_id")
            digest = image.get("sha256")
            if not patient or not digest:
                raise ValueError("Patient and image SHA-256 required")
            if patient in patients and patients[patient] != split:
                raise ValueError("Patient leakage")
            if digest in hashes or image["id"] in identifiers:
                raise ValueError("Duplicate image or image ID")
            patients[patient] = split
            hashes[digest] = split
            identifiers[image["id"]] = split
        image_ids = {image["id"] for image in documents[split]["images"]}
        if any(a["image_id"] not in image_ids for a in documents[split]["annotations"]):
            raise ValueError("Orphan split annotation")
    return True

def make_splits(document, seed=42, official=None):
    patients = sorted({image["patient_id"] for image in document["images"]})
    if len(patients)<3:
        raise ValueError("At least three patients needed for nonempty partitions")
    if official is None:
        random.Random(seed).shuffle(patients)
        validation_count = max(1,round(len(patients)*0.15))
        test_count = max(1,round(len(patients)*0.15))
        assignment = {p:"train" for p in patients}
        assignment.update({p:"validation" for p in patients[:validation_count]})
        assignment.update({p:"test" for p in patients[validation_count:validation_count+test_count]})
    else:
        assignment = dict(official)
        if set(assignment)!=set(patients) or set(assignment.values())!=set(NAMES):
            raise ValueError("Official assignments must cover all patients and partitions")
    documents = {}
    for split in NAMES:
        part = copy.deepcopy(document)
        part["images"] = [i for i in part["images"] if assignment[i["patient_id"]]==split]
        ids = {i["id"] for i in part["images"]}
        part["annotations"] = [a for a in part["annotations"] if a["image_id"] in ids]
        documents[split] = part
    validate_splits(documents)
    manifest = {"seed":seed,"official":official is not None,"assignments":assignment,
                "source_sha256":hashlib.sha256(json.dumps(document,sort_keys=True).encode()).hexdigest()}
    return documents, manifest
