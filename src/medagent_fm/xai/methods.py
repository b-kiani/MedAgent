"""Saliency methods compared in notebook 05 (same pointing-game and occlusion protocol as xai.benchmark).

    gradcam      Grad-CAM (Selvaraju 2017) on the last spatial block
    gradcampp    Grad-CAM++ (Chattopadhay 2018): positive-gradient weighting with the closed-form alphas
    ig           Integrated Gradients (Sundararajan 2017): 16-step Riemann path from a flat grey baseline,
                 |attribution| summed over channels, then box-smoothed (the pointing game uses the arg-max,
                 which a single noisy pixel would otherwise decide)
    rollout      attention rollout (Abnar & Zuidema 2020) for ViT backbones: class-agnostic, so the same map
                 is used for every finding of an image

Every method maps a normalised input batch (B, 3, H, W) and a class index to (B, H, W) maps in [0, 1].
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.cache import box_to_input_frame, gpu_prep
from .benchmark import _n_prefix, cam_layout
from .explain import GradCAM, occlusion_counterfactual


def _norm01(cam: torch.Tensor) -> np.ndarray:
    cam = cam - cam.amin(dim=(-2, -1), keepdim=True)
    cam = cam / cam.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
    return cam.detach().float().cpu().numpy()


def _to_maps(a: torch.Tensor, layout: str, n_prefix: int) -> torch.Tensor:
    if layout == "tokens" or a.ndim == 3:
        a = a[:, n_prefix:]
        h = int(round(a.shape[1] ** 0.5))
        return a.transpose(1, 2).reshape(a.size(0), -1, h, h)
    if layout == "nhwc":
        return a.permute(0, 3, 1, 2)
    return a


class GradCAMpp(GradCAM):
    def __call__(self, x: torch.Tensor, class_idx: int, forward_fn=None) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = (forward_fn or self.model)(x)
        score = logits[:, class_idx]
        score.sum().backward()
        a = _to_maps(self.acts, self.layout, self.n_prefix).float()
        g = _to_maps(self.grads, self.layout, self.n_prefix).float()
        # closed-form alphas for an exponential score (Chattopadhay et al. 2018, eq. 19)
        g2, g3 = g.pow(2), g.pow(3)
        denom = 2 * g2 + a.sum(dim=(2, 3), keepdim=True) * g3
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        w = (alpha * F.relu(g)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return _norm01(cam)


class IntegratedGradients:
    def __init__(self, model: nn.Module, steps: int = 16, smooth: int = 15):
        self.model, self.steps, self.smooth = model, steps, smooth

    def remove(self):
        pass

    def __call__(self, x: torch.Tensor, class_idx: int, forward_fn=None) -> np.ndarray:
        f = forward_fn or self.model
        base = torch.full_like(x, float(x.mean()))
        total = torch.zeros_like(x)
        alphas = (torch.arange(self.steps, device=x.device, dtype=x.dtype) + 0.5) / self.steps
        if x.size(0) == 1:  # one image: all path points in one batch
            xi = (base + alphas.view(-1, 1, 1, 1) * (x - base)).detach().requires_grad_(True)
            (g,) = torch.autograd.grad(f(xi)[:, class_idx].sum(), xi)
            total = g.detach().sum(0, keepdim=True)
        else:
            for a in alphas:
                xi = (base + a * (x - base)).detach().requires_grad_(True)
                (g,) = torch.autograd.grad(f(xi)[:, class_idx].sum(), xi)
                total += g.detach()
        attr = ((x - base) * total / self.steps).abs().sum(1, keepdim=True)
        if self.smooth > 1:
            attr = F.avg_pool2d(attr, self.smooth, stride=1, padding=self.smooth // 2, count_include_pad=False)
        return _norm01(attr[:, 0])


class AttentionRollout:
    """Rollout over all blocks of a timm ViT. Turns off fused attention so the probabilities can be hooked."""

    def __init__(self, vit: nn.Module, n_prefix: int = 1, discard_ratio: float = 0.0):
        self.vit, self.n_prefix, self.discard = vit, n_prefix, discard_ratio
        self.attn: list[torch.Tensor] = []
        self.hooks = []
        for blk in vit.blocks:
            blk.attn.fused_attn = False
            self.hooks.append(blk.attn.attn_drop.register_forward_hook(lambda m, i, o: self.attn.append(o.detach())))

    def remove(self):
        for h in self.hooks:
            h.remove()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, class_idx: int = 0, forward_fn=None) -> np.ndarray:
        self.attn = []
        (forward_fn or self.vit)(x)
        b = x.size(0)
        res = None
        for a in self.attn:
            a = a.float().mean(1)                                     # heads
            if self.discard > 0:
                flat = a.view(b, -1)
                k = int(flat.size(1) * self.discard)
                idx = flat.topk(k, dim=1, largest=False).indices
                flat.scatter_(1, idx, 0)
            eye = torch.eye(a.size(-1), device=a.device).expand_as(a)
            a = (a + eye) / 2
            a = a / a.sum(-1, keepdim=True)
            res = a if res is None else a @ res
        cls = res[:, 0, self.n_prefix:]                               # CLS -> patch tokens
        h = int(round(cls.size(1) ** 0.5))
        cam = cls.reshape(b, 1, h, h)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return _norm01(cam)


def make_method(name: str, model, encoder: str, layer):
    """model is medagent_fm.models.classifier.ImageClassifier (or compatible); layer its CAM layer."""
    npre = _n_prefix(model, encoder)
    if name == "gradcam":
        return GradCAM(model, layer, layout=cam_layout(encoder), n_prefix=npre)
    if name == "gradcampp":
        return GradCAMpp(model, layer, layout=cam_layout(encoder), n_prefix=npre)
    if name == "ig":
        return IntegratedGradients(model)
    if name == "rollout":
        if cam_layout(encoder) != "tokens":
            raise ValueError("attention rollout needs a ViT backbone")
        return AttentionRollout(model.enc.model, n_prefix=npre)
    raise ValueError(name)


def pointing_game_method(method, boxes: pd.DataFrame, mm, geo, img_size: int, labels: list[str], device,
                         forward_fn=None) -> pd.DataFrame:
    """boxes.row indexes mm/geo (a full cache, or a subset cache with remapped rows)."""
    rows = []
    for r in boxes.itertuples(index=False):
        g = geo[r.row]
        x0, y0, w, h = box_to_input_frame(r.x, r.y, r.w, r.h, g)
        x = gpu_prep(torch.from_numpy(np.array(mm[r.row]))[None, None].to(device))
        c = method(x, labels.index(r.label), forward_fn=forward_fn)[0]
        py, px = np.unravel_index(np.argmax(c), c.shape)
        _, _, _, padx, pady = g
        content = (img_size - 2 * padx) * (img_size - 2 * pady)
        rows.append({"box_id": r.box_id, "image_id": r.image_id, "label": r.label,
                     "hit": bool((x0 <= px <= x0 + w) and (y0 <= py <= y0 + h)),
                     "chance_hit": float(min(1.0, w * h / max(content, 1)))})
    return pd.DataFrame(rows)


def occlusion_method(model, method, mm, rows: np.ndarray, p: np.ndarray, device, n_images: int = 600,
                     min_p: float = 0.5, seed: int = 0, batch: int = 16) -> pd.DataFrame:
    """rows[i] is the cache row of prediction i; p the model's probabilities for those images."""
    top = p.argmax(1)
    cand = np.where(p.max(1) > min_p)[0]
    if len(cand) > n_images:
        cand = np.random.default_rng(seed).choice(cand, n_images, replace=False)
    out = []
    for k in range(0, len(cand), batch):
        chunk = cand[k:k + batch]
        for j in np.unique(top[chunk]):
            sub = chunk[top[chunk] == j]
            x = gpu_prep(torch.from_numpy(np.stack([np.array(mm[rows[t]]) for t in sub]))[:, None].to(device))
            c = method(x, int(j))
            with torch.no_grad():
                o = occlusion_counterfactual(lambda z: model(z), x, c, int(j), seed=int(k))
            for t, ds, dr in zip(sub, o["drop_salient"], o["drop_random"]):
                out.append({"index": int(t), "label_index": int(j), "drop_salient": float(ds), "drop_moved_mask": float(dr)})
    return pd.DataFrame(out, columns=["index", "label_index", "drop_salient", "drop_moved_mask"])


@torch.no_grad()
def box_evidence_test(prob_fn, boxes: pd.DataFrame, load_img, labels: list[str], seed: int = 0) -> pd.DataFrame:
    """Evidence sensitivity: P(finding) on the image, with the expert box masked, and with the same box moved.

    prob_fn(images (B,1,H,W) float [0,1], label) -> (B,) probabilities; load_img(row) -> (img (H,W) float [0,1],
    box (x0, y0, w, h) in that image's pixel frame). Used for classifiers and VLMs alike."""
    rng = np.random.default_rng(seed)
    out = []
    for r in boxes.itertuples(index=False):
        img, (x0, y0, w, h) = load_img(r)
        H, W = img.shape
        x0, y0 = int(max(0, x0)), int(max(0, y0))
        w, h = int(max(1, min(w, W - x0))), int(max(1, min(h, H - y0)))
        fill = float(img.mean())
        masked = img.copy()
        masked[y0:y0 + h, x0:x0 + w] = fill
        # same-size box at another location inside the image, not overlapping the original box
        for _ in range(50):
            mx, my = int(rng.integers(0, max(1, W - w))), int(rng.integers(0, max(1, H - h)))
            if mx + w <= x0 or mx >= x0 + w or my + h <= y0 or my >= y0 + h:
                break
        moved = img.copy()
        moved[my:my + h, mx:mx + w] = fill
        batch = torch.from_numpy(np.stack([img, masked, moved])[:, None].astype(np.float32))
        p = prob_fn(batch, r.label)
        out.append({"box_id": r.box_id, "image_id": r.image_id, "label": r.label, "p_orig": float(p[0]),
                    "p_box_masked": float(p[1]), "p_moved_mask": float(p[2]),
                    "box_frac": float(w * h / (W * H))})
    df = pd.DataFrame(out)
    if len(df):
        df["drop_box"] = df.p_orig - df.p_box_masked
        df["drop_moved"] = df.p_orig - df.p_moved_mask
    return df
