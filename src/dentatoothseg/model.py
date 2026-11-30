from torchvision.models.detection import maskrcnn_resnet50_fpn

def build_model(config):
    # "imagenet" uses ResNet-50 ImageNet backbone for transfer learning
    backbone_weights = "DEFAULT" if config.get("initialization") == "imagenet" else None
    return maskrcnn_resnet50_fpn(
        weights=None, weights_backbone=backbone_weights, num_classes=2,
        min_size=config["resolution"], max_size=config["resolution"],
        rpn_pre_nms_top_n_train=128, rpn_post_nms_top_n_train=64,
        rpn_pre_nms_top_n_test=64, rpn_post_nms_top_n_test=32,
        box_batch_size_per_image=64, box_detections_per_img=config.get("detections_per_image", 10),
        box_score_thresh=0.0)
