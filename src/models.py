"""Model factory. Every model is a timm ImageNet-pretrained backbone with a new 4-class head."""
from __future__ import annotations

import timm
import torch.nn as nn

from .config import NUM_CLASSES

# key -> (timm model name, input size)
MODEL_ZOO = {
    "inceptionv3": ("inception_v3.tv_in1k", 299),                        # base paper's best model
    "convnextv2_tiny": ("convnextv2_tiny.fcmae_ft_in22k_in1k", 224),     # ConvNeXt V2 (2023)
    "dinov3_vitb16": ("vit_base_patch16_dinov3.lvd1689m", 224),         # DINOv3 ViT-B/16 (2025)
    "dinov3_convnext_tiny": ("convnext_tiny.dinov3_lvd1689m", 224),     # lighter DINOv3 variant
    "swinv2_tiny": ("swinv2_tiny_window8_256.ms_in1k", 256),             # Swin V2 (optional)
}


def build_model(key: str, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                drop_rate: float = 0.2) -> tuple[nn.Module, dict]:
    """Return (model, data_config). data_config has input_size/mean/std for the transforms."""
    name, size = MODEL_ZOO[key]
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)
    cfg = timm.data.resolve_model_data_config(model)
    cfg["img_size"] = size
    cfg["timm_name"] = name
    return model, cfg


def count_params(model: nn.Module) -> float:
    """Parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6
