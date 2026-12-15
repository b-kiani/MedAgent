"""Explainability tools used by the Explainability Agent.

- Grad-CAM on any conv/ViT layer (hook-based, no extra dependency)
- modality attribution from fusion gates / cross-attention weights
- occlusion counterfactual: does masking the highlighted region change the prediction?
  (a faithfulness check for the saliency map, cf. perturbation-based faithfulness audits)
- SHAP for the tabular EHR branch (optional dependency `shap`)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM via hooks. layout: "nchw" (CNNs), "nhwc" (timm Swin stages) or "tokens" (ViT blocks;
    the first n_prefix tokens, e.g. CLS, are dropped and the rest reshaped to a square grid)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module, layout: str = "nchw", n_prefix: int = 1,
                 reshape_vit: tuple[int, int] | None = None):
        self.model, self.layer, self.layout, self.n_prefix, self.reshape_vit = model, target_layer, layout, n_prefix, reshape_vit
        self.acts = self.grads = None
        self.h1 = target_layer.register_forward_hook(self._fwd)
        self.h2 = target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o):
        self.acts = o

    def _bwd(self, m, gi, go):
        self.grads = go[0]

    def remove(self):
        self.h1.remove()
        self.h2.remove()

    def __call__(self, x: torch.Tensor, class_idx: int, forward_fn=None) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = (forward_fn or self.model)(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        logits[:, class_idx].sum().backward()
        a, g = self.acts, self.grads
        if self.layout == "tokens" or a.ndim == 3:
            a, g = a[:, self.n_prefix:], g[:, self.n_prefix:]
            h, w = self.reshape_vit or (int(round(a.shape[1] ** 0.5)),) * 2
            a = a.transpose(1, 2).reshape(a.size(0), -1, h, w)
            g = g.transpose(1, 2).reshape(g.size(0), -1, h, w)
        elif self.layout == "nhwc":
            a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
        w_c = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w_c * a).sum(1, keepdim=True)).float()
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp(min=1e-8)
        return cam[:, 0].detach().cpu().numpy()


@torch.no_grad()
def occlusion_counterfactual(predict_fn, x: torch.Tensor, cam: np.ndarray, class_idx: int,
                             top_frac: float = 0.15, fill: float | None = None, seed: int = 0) -> dict:
    """Mask the top-`top_frac` salient pixels and report the drop in predicted probability.

    Comparator: the same-shaped mask moved to another location (rolled by roughly half the
    image plus jitter), so area and shape match and only the location differs. A faithful
    saliency map should give a larger drop for the salient mask than for the moved one.
    """
    b, _, h, w = x.shape
    flat = cam.reshape(b, -1)
    k = max(1, int(top_frac * flat.shape[1]))
    thr = np.partition(flat, -k, axis=1)[:, -k][:, None]
    sal = (flat >= thr).reshape(cam.shape)
    rng = np.random.default_rng(seed)
    moved = np.stack([np.roll(m, (h // 2 + rng.integers(-h // 8, h // 8 + 1), w // 2 + rng.integers(-w // 8, w // 8 + 1)), axis=(0, 1))
                      for m in sal])
    fill_val = float(x.mean()) if fill is None else fill
    m_sal = torch.from_numpy(sal).to(x.device).unsqueeze(1)
    m_mov = torch.from_numpy(moved).to(x.device).unsqueeze(1)
    p0 = torch.sigmoid(predict_fn(x).float())[:, class_idx]
    p_sal = torch.sigmoid(predict_fn(torch.where(m_sal, torch.full_like(x, fill_val), x)).float())[:, class_idx]
    p_mov = torch.sigmoid(predict_fn(torch.where(m_mov, torch.full_like(x, fill_val), x)).float())[:, class_idx]
    return {"p_orig": p0.cpu().numpy(), "drop_salient": (p0 - p_sal).cpu().numpy(),
            "drop_random": (p0 - p_mov).cpu().numpy()}


def modality_attribution(fusion_module) -> dict[str, np.ndarray] | None:
    if getattr(fusion_module, "last_gates", None):
        return {k: v.cpu().numpy() for k, v in fusion_module.last_gates.items()}
    if getattr(fusion_module, "last_attn", None) is not None:
        return {"cross_attention": fusion_module.last_attn.squeeze(1).cpu().numpy()}
    return None


def shap_tabular(predict_proba, background: np.ndarray, x: np.ndarray, feature_names: list[str]):
    try:
        import shap
    except ImportError as e:
        raise ImportError("pip install shap to explain the EHR branch") from e
    explainer = shap.KernelExplainer(predict_proba, background)
    return explainer.shap_values(x, nsamples=200), feature_names
