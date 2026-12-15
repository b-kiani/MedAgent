"""Saliency benchmark used to compare image encoders on the same footing.

Pointing game: for each radiologist box in the NIH test split (BBox_List_2017), Grad-CAM for that box's
finding is computed and counted as a hit when its maximum falls inside the box. "Chance" is the box's
share of the image content area, i.e. the hit rate of a uniformly random point.

Occlusion faithfulness: for test images with a confident positive prediction, the most salient region is
masked and the drop in that finding's probability is compared with masking a region of the same shape
moved elsewhere (see xai.explain.occlusion_counterfactual). A faithful map gives salient drop > moved drop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data.cache import box_to_input_frame, gpu_prep
from .explain import GradCAM, occlusion_counterfactual

LABEL_MAP = {"Infiltrate": "Infiltration"}


def _n_prefix(model, encoder: str) -> int:
    """Leading non-patch tokens (CLS, registers) to drop before reshaping ViT tokens; Swin has none."""
    if encoder == "swin_tiny":
        return 0
    return int(getattr(getattr(getattr(model, "enc", None), "model", None), "num_prefix_tokens", 1))


def cam_layout(encoder: str) -> str:
    if encoder in ("vit_base", "dinov2_vitb14"):
        return "tokens"
    if encoder == "swin_tiny":
        return "nhwc"
    return "nchw"


def load_test_boxes(bbox_csv: str, nih: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """NIH expert boxes on test-split images, one row per box, with the image's row in `nih`."""
    bb = pd.read_csv(bbox_csv)
    bb.columns = [c.strip() for c in bb.columns]
    xcol, ycol, wcol, hcol = [c for c in bb.columns if c.lower().startswith(("bbox", "y", "w", "h"))][:4]
    pos = pd.Series(np.arange(len(nih)), index=nih["image_id"].values)
    test_ids = set(nih.loc[nih["split"] == "test", "image_id"])
    bb = bb[bb["Image Index"].isin(test_ids)].copy()
    bb["label"] = bb["Finding Label"].map(lambda s: LABEL_MAP.get(s, s))
    bb = bb[bb["label"].isin(labels)].reset_index(drop=True)
    return pd.DataFrame({"box_id": np.arange(len(bb)), "image_id": bb["Image Index"].values, "label": bb["label"].values,
                         "row": pos.loc[bb["Image Index"].values].to_numpy(), "x": bb[xcol].values, "y": bb[ycol].values,
                         "w": bb[wcol].values, "h": bb[hcol].values})


def pointing_game(model, encoder: str, layer, boxes: pd.DataFrame, mm, geo, img_size: int, labels: list[str], device) -> pd.DataFrame:
    n_prefix = _n_prefix(model, encoder)
    cam = GradCAM(model, layer, layout=cam_layout(encoder), n_prefix=n_prefix)
    rows = []
    try:
        for r in boxes.itertuples(index=False):
            g = geo[r.row]
            x0, y0, w, h = box_to_input_frame(r.x, r.y, r.w, r.h, g)
            x = gpu_prep(torch.from_numpy(np.array(mm[r.row]))[None, None].to(device))
            c = cam(x, labels.index(r.label))[0]
            py, px = np.unravel_index(np.argmax(c), c.shape)
            _, _, _, padx, pady = g
            content = (img_size - 2 * padx) * (img_size - 2 * pady)
            rows.append({"box_id": r.box_id, "image_id": r.image_id, "label": r.label,
                         "hit": bool((x0 <= px <= x0 + w) and (y0 <= py <= y0 + h)),
                         "chance_hit": float(min(1.0, w * h / max(content, 1)))})
    finally:
        cam.remove()
    return pd.DataFrame(rows)


def occlusion_test(model, encoder: str, layer, mm, test_rows: np.ndarray, p_test: np.ndarray, device,
                   n_images: int = 600, min_p: float = 0.5, seed: int = 0, batch: int = 16) -> pd.DataFrame:
    n_prefix = _n_prefix(model, encoder)
    cam = GradCAM(model, layer, layout=cam_layout(encoder), n_prefix=n_prefix)
    top = p_test.argmax(1)
    cand = np.where(p_test.max(1) > min_p)[0]
    if len(cand) > n_images:
        cand = np.random.default_rng(seed).choice(cand, n_images, replace=False)
    out = []
    try:
        for k in range(0, len(cand), batch):
            chunk = cand[k:k + batch]
            for j in np.unique(top[chunk]):
                sub = chunk[top[chunk] == j]
                x = gpu_prep(torch.from_numpy(np.stack([np.array(mm[test_rows[t]]) for t in sub]))[:, None].to(device))
                c = cam(x, int(j))
                o = occlusion_counterfactual(lambda z: model(z), x, c, int(j), seed=int(k))
                for t, ds, dr in zip(sub, o["drop_salient"], o["drop_random"]):
                    out.append({"test_index": int(t), "label_index": int(j), "drop_salient": float(ds), "drop_moved_mask": float(dr)})
    finally:
        cam.remove()
    return pd.DataFrame(out)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes a, b."""
    from scipy.stats import binomtest

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(n10, n01 + n10, 0.5).pvalue)


def cluster_boot_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Percentile CI of a mean, resampling clusters (e.g. images with several boxes)."""
    values = np.asarray(values, float)
    _, inv = np.unique(clusters, return_inverse=True)
    k = int(inv.max()) + 1
    s = np.bincount(inv, weights=values, minlength=k)
    c = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        means.append((w * s).sum() / max((w * c).sum(), 1))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
