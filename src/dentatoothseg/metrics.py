"""Instance metrics for a single tooth category, evaluated in original image space."""
import copy
import torch


def instance_overlap(predicted, scores, truth, score_threshold=0.5, matching_iou=0.5):
    """Score-ordered one-to-one matching. Unmatched instances contribute zero."""
    if predicted.ndim != 3 or truth.ndim != 3 or predicted.shape[1:] != truth.shape[1:]:
        raise ValueError("Expected matching N,H,W mask dimensions")
    if scores.shape != (len(predicted),) or not torch.isfinite(scores).all():
        raise ValueError("Invalid scores")
    for masks in (predicted, truth):
        if not ((masks == 0) | (masks == 1)).all():
            raise ValueError("Masks must be binary")
    if not 0 <= score_threshold <= 1 or not 0 < matching_iou <= 1:
        raise ValueError("Invalid thresholds")
    predicted, truth, scores = predicted.cpu().bool(), truth.cpu().bool(), scores.cpu()
    order = [int(i) for i in torch.argsort(scores, descending=True, stable=True) if scores[i] >= score_threshold]
    available = set(range(len(truth)))
    iou_sum = dice_sum = 0.0
    matches = 0
    for index in order:
        candidates = []
        for target in sorted(available):
            intersection = (predicted[index] & truth[target]).sum().item()
            union = (predicted[index] | truth[target]).sum().item()
            iou = intersection / union if union else 0.0
            candidates.append((iou, -target, intersection))
        if not candidates:
            continue
        iou, negative_target, intersection = max(candidates)
        if iou < matching_iou:
            continue
        target = -negative_target
        available.remove(target)
        matches += 1
        iou_sum += iou
        dice_sum += 2*intersection/(predicted[index].sum().item()+truth[target].sum().item())
    denominator = len(order)+len(truth)-matches
    return {"tp": matches, "fp": len(order)-matches, "fn": len(truth)-matches,
            "iou_sum": iou_sum, "dice_sum": dice_sum, "denominator": denominator,
            "instance_iou": iou_sum/denominator if denominator else None,
            "instance_dice": dice_sum/denominator if denominator else None}


def mask_ap(ground_truth, predictions):
    """COCO dictionaries and result records with RLE segmentations and scores."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO()
    gt.dataset = copy.deepcopy(ground_truth)
    gt.dataset.setdefault("info", {})
    gt.createIndex()
    if not gt.getAnnIds():
        return {"mask_ap": None, "mask_ap50": None, "mask_ap75": None}
    if predictions:
        detections = gt.loadRes(copy.deepcopy(predictions))
    else:
        detections = COCO()
        detections.dataset = {"images": copy.deepcopy(gt.dataset["images"]),
                              "categories": copy.deepcopy(gt.dataset["categories"]), "annotations": []}
        detections.createIndex()
    evaluator = COCOeval(gt, detections, "segm")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return dict(zip(("mask_ap", "mask_ap50", "mask_ap75"),
                    (float(value) for value in evaluator.stats[:3])))
