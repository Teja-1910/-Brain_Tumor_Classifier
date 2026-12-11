"""Model factory. Every model is a timm ImageNet-pretrained backbone with a new 4-class head."""
from __future__ import annotations

import timm
import torch.nn as nn

from .config import NUM_CLASSES

# key -> (timm model name, input size)
MODEL_ZOO = {
    "inceptionv3": ("inception_v3.tv_in1k", 299),                        # base paper's best model
    "convnextv2_tiny": ("convnextv2_tiny.fcmae_ft_in22k_in1k", 224),     # ConvNeXt V2 (2023)
    "convnextv2_tiny_384": ("convnextv2_tiny.fcmae_ft_in22k_in1k_384", 384),  # same, fine-tuned at 384 px
    "dinov3_vitb16": ("vit_base_patch16_dinov3.lvd1689m", 224),         # DINOv3 ViT-B/16 (2025)
    "dinov3_convnext_tiny": ("convnext_tiny.dinov3_lvd1689m", 224),     # lighter DINOv3 variant
    "swinv2_tiny": ("swinv2_tiny_window8_256.ms_in1k", 256),             # Swin V2 (optional)
    "efficientnetv2_s": ("tf_efficientnetv2_s.in21k_ft_in1k", 300),      # EfficientNetV2-S (2021), ImageNet-21k
}


def build_model(key: str, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                drop_rate: float = 0.2, drop_path_rate: float | None = None) -> tuple[nn.Module, dict]:
    """Return (model, data_config). data_config has input_size/mean/std for the transforms.
    drop_path_rate: stochastic depth (randomly skips residual blocks while training); None = model default."""
    name, size = MODEL_ZOO[key]
    extra = {} if drop_path_rate is None else {"drop_path_rate": drop_path_rate}
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate, **extra)
    cfg = timm.data.resolve_model_data_config(model)
    cfg["img_size"] = size
    cfg["timm_name"] = name
    return model, cfg


def count_params(model: nn.Module) -> float:
    """Parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6
