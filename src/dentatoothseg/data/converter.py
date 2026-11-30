"""IOP contours to COCO using the installed COCO rasterizer."""
import hashlib
import math
from pathlib import Path
from pycocotools import mask as mask_api
from dentatoothseg.artifacts import write_json

def validate_polygon(points, width, height):
    points = [tuple(point) for point in points]
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(points) < 3 or len(set(points)) != len(points):
        raise ValueError("Degenerate contour")
    if any(len(p) != 2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in p) for p in points):
        raise ValueError("Invalid coordinates")
    if any(not (0 <= x <= width and 0 <= y <= height) for x,y in points):
        raise ValueError("Coordinates outside image")
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a,b,c):
        return cross(a,b,c) == 0 and min(a[0],b[0]) <= c[0] <= max(a[0],b[0]) and min(a[1],b[1]) <= c[1] <= max(a[1],b[1])
    edges = list(zip(points, points[1:]+points[:1]))
    for i,(a,b) in enumerate(edges):
        for j in range(i+1,len(edges)):
            if j == i+1 or (i == 0 and j == len(edges)-1):
                continue
            c,d = edges[j]
            if (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0) or any((on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b))):
                raise ValueError("Self-intersecting contour")
    if sum(a[0]*b[1]-b[0]*a[1] for a,b in edges) == 0:
        raise ValueError("Zero polygon area")
    return [value for point in points for value in point]

def convert_records(records, source):
    """Records carry image dimensions, source JSON and hashes; no file extraction."""
    output = {"info":source,"images":[],"categories":[{"id":1,"name":"tooth"}],"annotations":[]}
    anomalies = []
    paths = set()
    for image_id,record in enumerate(sorted(records,key=lambda r:r["file_name"]),1):
        path = record["file_name"]
        if path in paths:
            raise ValueError("Duplicate image")
        paths.add(path)
        width,height = record["width"],record["height"]
        if type(width) is not int or type(height) is not int or min(width,height)<=0:
            raise ValueError("Invalid dimensions")
        payload = record["annotation"]
        patient = record["patient_id"]
        if not isinstance(patient,str) or not patient.strip():
            raise ValueError("Patient identifier required")
        if payload["annotation_count"] != len(payload["teeth"]):
            raise ValueError("Annotation count mismatch")
        output["images"].append({key:record[key] for key in
            ("file_name","width","height","patient_id","view","sha256")}|{"id":image_id})
        seen = set()
        for tooth in payload["teeth"]:
            original_id = tooth["appearance_idx"]
            if original_id in seen:
                raise ValueError("Duplicate instance ID")
            seen.add(original_id)
            contours = tooth["contours"]
            if not contours or tooth["contour_count"] != len(contours):
                raise ValueError("Invalid contour count")
            polygons = [validate_polygon(p,width,height) for p in contours]
            encoded = mask_api.merge(mask_api.frPyObjects(polygons,height,width))
            area = float(mask_api.area(encoded))
            if area <= 0:
                raise ValueError("Empty raster mask")
            bbox = mask_api.toBbox(encoded).tolist()
            encoded["counts"] = encoded["counts"].decode("ascii")
            raw_area = tooth["pixel_area"]
            if type(raw_area) not in (int,float) or not math.isfinite(raw_area):
                raise ValueError("Invalid source area")
            delta = area-raw_area
            raw_box = [tooth[k] for k in ("x_min","y_min","x_max","y_max")]
            if delta != 0:
                anomalies.append({"image_id":image_id,"original_instance_id":original_id,
                                  "kind":"area_difference","source":raw_area,"raster":area,"delta":delta})
            fdi = str(tooth["FDI_NUM"])
            output["annotations"].append({
                "id":len(output["annotations"])+1,"image_id":image_id,"category_id":1,
                "segmentation":encoded,"bbox":bbox,"area":area,"iscrowd":0,
                "fdi":fdi,"original_instance_id":original_id,"source_bbox_xyxy":raw_box,
                "source_area":raw_area,"source_contours":contours,
                "source_annotation_sha256":record["annotation_sha256"]})
    output["info"] = dict(source, rasterization="pycocotools polygon union; bbox XYWH from binary mask",
                          anomalies=anomalies)
    return output

def write_conversion(path, records, source):
    write_json(path, convert_records(records,source))
