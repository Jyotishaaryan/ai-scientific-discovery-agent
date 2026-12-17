"""MobileNetV3 (small) transfer-learning model.

Purpose: the single model architecture used by both experiments. ImageNet-pretrained
weights are used when available (downloaded once by torchvision); the final classifier
layer is replaced to match the number of selected classes.
"""
import torch
from torch import nn
from torchvision import models


class ModelError(RuntimeError):
    pass


def build_model(num_classes: int, pretrained: bool = True, freeze_backbone: bool = True) -> nn.Module:
    if num_classes < 2:
        raise ModelError("num_classes must be >= 2")
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        model = models.mobilenet_v3_small(weights=weights)
    except Exception as exc:
        if pretrained:
            raise ModelError(
                "Could not download pretrained MobileNetV3 weights (internet needed once). "
                "Connect to the internet or set training.pretrained=false (lower accuracy). Details: " + str(exc)
            ) from exc
        raise
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    in_f = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_f, num_classes)
    return model
