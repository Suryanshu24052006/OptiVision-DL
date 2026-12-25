"""Shared constants, seeding and model factory."""
import random

import numpy as np
import timm
import torch

IMG = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet stats (pretrained backbone)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # faster convs on T4; results reproducible to ~1e-3, not bitwise


# Default = edge model. Tan & Le 2019: B0 = 0.39 GFLOPs / 5.3M params vs ResNet-50 = 4.1 GFLOPs / 26M at
# similar ImageNet top-1. Stronger (bigger, slower) timm backbones for an accuracy-first comparison:
ARCHS = {
    "b0": "efficientnet_b0.ra_in1k",                   # 5.3M  edge default
    "b3": "efficientnet_b3.ra2_in1k",                  # 12M
    "v2s": "tf_efficientnetv2_s.in21k_ft_in1k",        # 21M  ImageNet-21k pretraining
    "convnext_t": "convnext_tiny.fb_in22k_ft_in1k",    # 28M  ImageNet-22k pretraining
}


def build_model(num_classes: int, pretrained: bool = True, arch: str = "b0") -> torch.nn.Module:
    return timm.create_model(ARCHS.get(arch, arch), pretrained=pretrained, num_classes=num_classes)


def cam_layer(model: torch.nn.Module) -> torch.nn.Module:
    """Last spatial feature layer for Grad-CAM (EfficientNet family: conv_head; ConvNeXt etc.: last stage)."""
    head = getattr(model, "conv_head", None)
    return head if head is not None else model.stages[-1]


def load_checkpoint(path, device: str = "cpu"):
    ck = torch.load(path, map_location=device)  # weights_only-safe: tensors + list[str]
    model = build_model(len(ck["classes"]), pretrained=False, arch=ck.get("arch", "b0"))
    model.load_state_dict(ck["model"])
    return model.eval().to(device), ck["classes"]
