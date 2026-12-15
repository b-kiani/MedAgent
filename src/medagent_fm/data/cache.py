"""Pre-normalized uint8 image cache (memmap) so GPU training is not bottlenecked by PNG decoding.

NIH ChestX-ray14 at 224 px: 112,120 x 224 x 224 bytes ~ 5.6 GB, built once with all CPU cores.
The cache stores the exact output of data_pipeline.load_and_normalize plus the geometry needed to
map original-pixel boxes (e.g. NIH BBox_List_2017) into the model input frame.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .data_pipeline import load_and_normalize


def _work(args):
    i, path, size = args
    try:
        img, geo = load_and_normalize(path, size=size, return_geometry=True)
        return i, (img * 255).round().astype(np.uint8), geo, True
    except Exception:
        return i, np.zeros((size, size), np.uint8), (0, 0, 0.0, 0, 0), False


def build_cache(paths: list[str], out_prefix: str | Path, size: int = 224, workers: int | None = None,
                chunksize: int = 64, log_every: int = 10000) -> dict:
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    n = len(paths)
    mm = np.lib.format.open_memmap(str(out_prefix) + ".npy", mode="w+", dtype=np.uint8, shape=(n, size, size))
    geo = np.zeros((n, 5), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    workers = workers or os.cpu_count() or 2
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (i, img, g, good) in enumerate(ex.map(_work, ((i, p, size) for i, p in enumerate(paths)), chunksize=chunksize)):
            mm[i] = img
            geo[i] = g
            ok[i] = good
            if log_every and (k + 1) % log_every == 0:
                print(f"  cached {k + 1}/{n}", flush=True)
    mm.flush()
    np.save(str(out_prefix) + "_geometry.npy", geo)
    np.save(str(out_prefix) + "_ok.npy", ok)
    meta = {"n": n, "size": size, "failed": int((~ok).sum())}
    Path(str(out_prefix) + "_meta.json").write_text(json.dumps(meta))
    return meta


def open_cache(prefix: str | Path):
    prefix = str(prefix)
    return (np.load(prefix + ".npy", mmap_mode="r"), np.load(prefix + "_geometry.npy"), np.load(prefix + "_ok.npy"))


class CachedCXR(Dataset):
    """Returns uint8 (1, H, W) tensors; normalization/augmentation happen on the GPU (see gpu_prep)."""

    def __init__(self, cache_prefix: str | Path, rows: np.ndarray, labels: np.ndarray, groups: np.ndarray | None = None):
        self.prefix, self.rows = str(cache_prefix), np.asarray(rows)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.groups = groups
        self._mm = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self._mm is None:  # open lazily inside each DataLoader worker
            self._mm = np.load(self.prefix + ".npy", mmap_mode="r")
        x = torch.from_numpy(np.array(self._mm[self.rows[i]])).unsqueeze(0)
        return x, torch.from_numpy(self.labels[i]), i


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def gpu_prep(x_u8: torch.Tensor, augment: bool = False) -> torch.Tensor:
    """uint8 (B,1,H,W) on device -> ImageNet-normalized float (B,3,H,W); light augmentation, no flips."""
    x = x_u8.float().div_(255.0)
    if augment:
        b = x.shape[0]
        gain = 0.9 + 0.2 * torch.rand(b, 1, 1, 1, device=x.device)
        bias = 0.05 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)
        x = (x * gain + bias).clamp_(0, 1)
        # random translation up to +-6% via affine grid (keeps laterality: no flips)
        theta = torch.zeros(b, 2, 3, device=x.device)
        s = 1 + 0.1 * (torch.rand(b, device=x.device) - 0.5)
        theta[:, 0, 0] = s
        theta[:, 1, 1] = s
        theta[:, :, 2] = 0.12 * (torch.rand(b, 2, device=x.device) - 0.5)
        grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
        x = torch.nn.functional.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    x = x.expand(-1, 3, -1, -1)
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


def box_to_input_frame(x: float, y: float, w: float, h: float, geometry: np.ndarray) -> tuple[float, float, float, float]:
    """Map an original-pixel box (x, y, w, h) into the padded model-input frame."""
    _, _, scale, px, py = geometry
    return x * scale + px, y * scale + py, w * scale, h * scale


def manifest_rows(manifest: pd.DataFrame, cache_order: pd.Series) -> np.ndarray:
    """Row index into the cache for each manifest row, given the image_id order used to build the cache."""
    pos = pd.Series(np.arange(len(cache_order)), index=cache_order.values)
    return pos.loc[manifest["image_id"].values].to_numpy()
