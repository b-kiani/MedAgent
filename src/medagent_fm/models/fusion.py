"""Multimodal fusion blocks compared in Phase 5/9 ablations.

All blocks take a dict of modality embeddings {name: (B, D_m)} plus optional token sequences,
and a presence mask {name: (B,) bool} so that missing modalities (the common case in real EHR +
imaging cohorts) are handled explicitly rather than zero-imputed.

    concat        late concatenation baseline
    gated         per-modality sigmoid gates (learned modality weighting)
    cross_attn    image tokens attend to text/EHR tokens (and vice versa), then pool
    hierarchical  intra-modality pooling -> pairwise cross-attention -> global transformer
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Project(nn.Module):
    def __init__(self, dims: dict[str, int], d: int):
        super().__init__()
        self.proj = nn.ModuleDict({k: nn.Sequential(nn.Linear(v, d), nn.LayerNorm(d)) for k, v in dims.items()})
        self.missing = nn.ParameterDict({k: nn.Parameter(torch.zeros(d)) for k in dims})

    def forward(self, feats: dict[str, torch.Tensor], present: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = {}
        for k, x in feats.items():
            z = self.proj[k](x)
            m = present[k].float().unsqueeze(-1)
            out[k] = m * z + (1 - m) * self.missing[k]  # learned "missing" embedding
        return out


class ConcatFusion(nn.Module):
    def __init__(self, dims: dict[str, int], d: int = 256):
        super().__init__()
        self.p = _Project(dims, d)
        self.out_dim = d * len(dims)
        self.order = list(dims)

    def forward(self, feats, present, tokens=None):
        z = self.p(feats, present)
        return torch.cat([z[k] for k in self.order], dim=-1)


class GatedFusion(nn.Module):
    def __init__(self, dims: dict[str, int], d: int = 256):
        super().__init__()
        self.p = _Project(dims, d)
        self.gate = nn.ModuleDict({k: nn.Linear(d * len(dims), 1) for k in dims})
        self.out_dim = d
        self.order = list(dims)
        self.last_gates: dict[str, torch.Tensor] = {}

    def forward(self, feats, present, tokens=None):
        z = self.p(feats, present)
        cat = torch.cat([z[k] for k in self.order], dim=-1)
        logits = torch.stack([self.gate[k](cat).squeeze(-1) for k in self.order], dim=-1)
        mask = torch.stack([present[k] for k in self.order], dim=-1)
        logits = logits.masked_fill(~mask, -1e4)
        w = torch.softmax(logits, dim=-1)
        self.last_gates = {k: w[:, i].detach() for i, k in enumerate(self.order)}  # for explainability
        return sum(w[:, i:i + 1] * z[k] for i, k in enumerate(self.order))


class CrossAttentionFusion(nn.Module):
    """Query modality (image) attends over the other modalities' tokens (or pooled vectors)."""

    def __init__(self, dims: dict[str, int], d: int = 256, heads: int = 8, query: str = "image", layers: int = 2):
        super().__init__()
        self.p = _Project(dims, d)
        self.query = query
        self.blocks = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.out_dim = 2 * d
        self.last_attn: torch.Tensor | None = None

    def forward(self, feats, present, tokens=None):
        z = self.p(feats, present)
        q = z[self.query].unsqueeze(1)                              # (B, 1, d)
        others = [k for k in z if k != self.query]
        kv = torch.stack([z[k] for k in others], dim=1)             # (B, M, d)
        pad = ~torch.stack([present[k] for k in others], dim=1)     # True = ignore
        all_missing = pad.all(dim=1)
        pad = pad.clone()
        pad[all_missing] = False                                    # avoid NaN rows; learned missing embeddings used
        h = q
        for attn, norm in zip(self.blocks, self.norms):
            a, w = attn(h, kv, kv, key_padding_mask=pad, need_weights=True)
            h = norm(h + a)
            self.last_attn = w.detach()                              # (B, 1, M) modality attribution
        h = h + self.ff(h)
        return torch.cat([z[self.query], h.squeeze(1)], dim=-1)


class HierarchicalFusion(nn.Module):
    """Pairwise cross-attention per modality pair, then a small transformer over fused tokens."""

    def __init__(self, dims: dict[str, int], d: int = 256, heads: int = 8, layers: int = 2):
        super().__init__()
        self.p = _Project(dims, d)
        self.order = list(dims)
        self.type_emb = nn.Parameter(torch.zeros(len(dims) + 1, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out_dim = d

    def forward(self, feats, present, tokens=None):
        z = self.p(feats, present)
        seq = torch.stack([z[k] for k in self.order], dim=1) + self.type_emb[1:].unsqueeze(0)
        cls = self.cls.expand(seq.size(0), -1, -1) + self.type_emb[:1].unsqueeze(0)
        x = torch.cat([cls, seq], dim=1)
        pad = torch.cat([torch.zeros_like(present[self.order[0]]).unsqueeze(1),
                         ~torch.stack([present[k] for k in self.order], dim=1)], dim=1)
        return self.tr(x, src_key_padding_mask=pad)[:, 0]


FUSIONS = {"concat": ConcatFusion, "gated": GatedFusion, "cross_attn": CrossAttentionFusion,
           "hierarchical": HierarchicalFusion}


class MultimodalClassifier(nn.Module):
    """Encoders -> fusion -> multi-label head (+ optional auxiliary per-modality heads)."""

    def __init__(self, encoders: nn.ModuleDict, fusion: str, n_labels: int, d: int = 256,
                 modality_dropout: float = 0.0, aux_heads: bool = True):
        super().__init__()
        self.encoders = encoders
        dims = {k: e.dim for k, e in encoders.items()}
        self.fusion = FUSIONS[fusion](dims, d=d)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.fusion.out_dim, n_labels))
        self.aux = nn.ModuleDict({k: nn.Linear(v, n_labels) for k, v in dims.items()}) if aux_heads else None
        self.modality_dropout = modality_dropout

    def forward(self, inputs: dict, present: dict[str, torch.Tensor]):
        feats = {}
        for k, enc in self.encoders.items():
            x = inputs[k]
            out = enc(x, next(self.parameters()).device) if k == "text" else enc(x)
            feats[k] = out.pooled
        if self.training and self.modality_dropout > 0:  # simulate realistic missingness
            present = {k: v & (torch.rand_like(v.float()) > self.modality_dropout) for k, v in present.items()}
        logits = self.head(self.fusion(feats, present))
        aux = {k: h(feats[k]) for k, h in self.aux.items()} if self.aux is not None else {}
        return logits, aux
