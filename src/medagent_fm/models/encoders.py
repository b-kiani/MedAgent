"""Encoder factory: vision, report-text and structured-EHR encoders.

Vision candidates (Phase 5 comparison): ImageNet ViT/Swin/ConvNeXt (timm), DINOv2 (timm),
BiomedCLIP (open_clip, hf-hub), RAD-DINO (transformers). Text candidates: Bio_ClinicalBERT,
CXR-BERT, BiomedCLIP text tower. All return (B, D) pooled features and optionally (B, T, D)
token features for cross-attention fusion.

Weights are fetched from the Hugging Face Hub / timm, which needs "Internet on" in the Kaggle
notebook settings (or attach them as Kaggle Models for offline runs).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

VISION_REGISTRY = {
    # name: (backend, identifier)
    "resnet50": ("timm", "resnet50.a1_in1k"),
    "densenet121": ("timm", "densenet121.tv_in1k"),
    "convnext_tiny": ("timm", "convnext_tiny.fb_in22k_ft_in1k"),
    "vit_base": ("timm", "vit_base_patch16_224.augreg2_in21k_ft_in1k"),
    "swin_tiny": ("timm", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"),
    "dinov2_vitb14": ("timm", "vit_base_patch14_dinov2.lvd142m"),
    "biomedclip": ("open_clip", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
    "rad_dino": ("hf", "microsoft/rad-dino"),
}

TEXT_REGISTRY = {
    "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
    "cxr_bert": "microsoft/BiomedVLP-CXR-BERT-specialized",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}


@dataclass
class EncoderOutput:
    pooled: torch.Tensor           # (B, D)
    tokens: torch.Tensor | None    # (B, T, D) or None


class VisionEncoder(nn.Module):
    def __init__(self, name: str = "densenet121", pretrained: bool = True, in_chans: int = 3,
                 freeze: bool = False, img_size: int = 224):
        super().__init__()
        backend, ident = VISION_REGISTRY[name]
        self.backend, self.name = backend, name
        if backend == "timm":
            import timm

            kw = {"img_size": img_size} if ("vit" in ident or "swin" in ident) else {}
            self.model = timm.create_model(ident, pretrained=pretrained, num_classes=0, in_chans=in_chans, **kw)
            self.dim = self.model.num_features
        elif backend == "open_clip":
            import open_clip

            model, _, _ = open_clip.create_model_and_transforms(ident)
            self.model = model.visual
            self.dim = model.text_projection.shape[1] if hasattr(model, "text_projection") and model.text_projection is not None else 512
        elif backend == "hf":
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(ident)
            self.dim = self.model.config.hidden_size
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> EncoderOutput:
        if self.backend == "timm":
            if hasattr(self.model, "forward_features"):
                feats = self.model.forward_features(x)
                tokens = None
                if feats.ndim == 4:      # CNN (B, C, H, W) -> tokens (B, HW, C)
                    tokens = feats.flatten(2).transpose(1, 2)
                elif feats.ndim == 3:    # ViT (B, T, C)
                    tokens = feats
                pooled = self.model.forward_head(feats, pre_logits=True)
                return EncoderOutput(pooled, tokens)
            return EncoderOutput(self.model(x), None)
        if self.backend == "open_clip":
            return EncoderOutput(self.model(x), None)
        out = self.model(pixel_values=x)
        return EncoderOutput(out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0],
                             out.last_hidden_state)


class TextEncoder(nn.Module):
    def __init__(self, name: str = "clinicalbert", freeze: bool = True, max_len: int = 256):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        ident = TEXT_REGISTRY[name]
        self.tok = AutoTokenizer.from_pretrained(ident, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(ident, trust_remote_code=True)
        self.dim = self.model.config.hidden_size
        self.max_len = max_len
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, texts: list[str], device: torch.device) -> EncoderOutput:
        enc = self.tok([t or "" for t in texts], padding=True, truncation=True, max_length=self.max_len,
                       return_tensors="pt").to(device)
        out = self.model(**enc)
        tokens = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1)
        return EncoderOutput(pooled, tokens)


class EHREncoder(nn.Module):
    """Tabular EHR encoder: per-feature embedding + missingness indicators + MLP."""

    def __init__(self, n_features: int, dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * n_features, dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.GELU(),
        )
        self.dim = dim

    def forward(self, x: torch.Tensor) -> EncoderOutput:
        missing = torch.isnan(x).float()
        x = torch.nan_to_num(x, nan=0.0)
        return EncoderOutput(self.net(torch.cat([x, missing], dim=-1)), None)
