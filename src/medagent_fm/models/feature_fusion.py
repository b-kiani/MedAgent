"""Fusion heads trained on pre-computed modality features (frozen image encoder).

Used for the open-data fusion experiment: the Stage-A image encoder is frozen, its pooled features are
extracted once, and fusion blocks (models.fusion) combine them with tabular metadata. Each tabular
variable is its own "modality" with a presence mask, so missing values use a learned embedding, cross-
attention attends over several tokens, and gate weights give per-variable attribution.

Modality dropout (training only) hides each droppable modality independently with probability p, which
trains the model to cope with metadata that is missing at inference time.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .fusion import FUSIONS


class FeatureFusionClassifier(nn.Module):
    def __init__(self, dims: dict[str, int], fusion: str, n_labels: int, d: int = 256,
                 droppable: tuple[str, ...] = (), p_drop: float = 0.0, head_dropout: float = 0.2):
        super().__init__()
        if len(dims) == 1:
            fusion = "concat"  # a single modality needs no fusion: projection + LayerNorm + head
        if fusion == "cross_attn" and "image" not in dims:
            fusion = "concat"
        self.fusion_name = fusion
        self.fusion = FUSIONS[fusion](dims, d=d)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(self.fusion.out_dim, n_labels))
        self.droppable = tuple(k for k in droppable if k in dims)
        self.p_drop = p_drop
        self.order = list(dims)

    def forward(self, feats: dict[str, torch.Tensor], present: dict[str, torch.Tensor]) -> torch.Tensor:
        present = dict(present)
        if self.training and self.p_drop > 0:
            for k in self.droppable:
                present[k] = present[k] & (torch.rand_like(present[k].float()) >= self.p_drop)
        return self.head(self.fusion(feats, present))
