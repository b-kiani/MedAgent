"""Image-only multi-label classifier used for Stage-A encoder comparison and as the agents' perception tool."""
from __future__ import annotations

import torch.nn as nn

from .encoders import VisionEncoder

# per-family defaults: CNNs tolerate higher LR; transformers need lower LR
ENCODER_LR = {"densenet121": 3e-4, "resnet50": 3e-4, "convnext_tiny": 2e-4,
              "vit_base": 1e-4, "swin_tiny": 1e-4, "dinov2_vitb14": 5e-5}


class ImageClassifier(nn.Module):
    def __init__(self, encoder: str, n_labels: int, pretrained: bool = True, img_size: int = 224):
        super().__init__()
        self.encoder_name = encoder
        self.enc = VisionEncoder(encoder, pretrained=pretrained, img_size=img_size)
        self.head = nn.Linear(self.enc.dim, n_labels)

    def forward(self, x):
        return self.head(self.enc(x).pooled)


def cam_target_layer(model: ImageClassifier):
    """Last spatial feature block for Grad-CAM, per backbone family."""
    m = model.enc.model
    name = model.encoder_name
    if name == "densenet121":
        return m.features.denseblock4 if hasattr(m, "features") else m.features
    if name == "resnet50":
        return m.layer4
    if name == "convnext_tiny":
        return m.stages[-1]
    if name in ("vit_base", "dinov2_vitb14"):
        return m.blocks[-1].norm1
    if name == "swin_tiny":
        return m.layers[-1]
    raise ValueError(f"no CAM layer defined for {name}")
