"""Point a manifest copied from another Kaggle session at the image files mounted in this session.

Kaggle may mount the same dataset under a different path in a new notebook. Row order, splits and labels
must stay exactly as in the source run (saved predictions index into them), so only `image_path` is
rewritten, by file name, from the files found under the data roots.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXT = (".png", ".jpg", ".jpeg")


def _read(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def _write(df: pd.DataFrame, p: Path):
    df.to_parquet(p, index=False) if p.suffix == ".parquet" else df.to_csv(p, index=False)


def relocate_manifest_images(manifest: Path, roots, sample: int = 300, log=print) -> dict:
    df = _read(manifest)
    has = df["image_path"].notna().to_numpy()
    rows = np.flatnonzero(has)
    if not len(rows):
        return {"manifest": manifest.name, "relocated": False, "reason": "no image paths"}
    probe = np.random.default_rng(0).choice(rows, min(sample, len(rows)), replace=False)
    if all(os.path.exists(df.at[i, "image_path"]) for i in probe):
        return {"manifest": manifest.name, "relocated": False, "reason": "paths already valid"}
    index: dict[str, str] = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith(IMG_EXT):
                    index.setdefault(f, os.path.join(dirpath, f))
    names = df.loc[has, "image_path"].map(lambda s: Path(str(s)).name)
    new = names.map(index)
    missing = int(new.isna().sum())
    df.loc[has, "image_path"] = new.where(new.notna(), df.loc[has, "image_path"])
    _write(df, manifest)
    res = {"manifest": manifest.name, "relocated": True, "n_images": int(has.sum()), "missing_after": missing}
    log(f"relocated image paths in {manifest.name}: {res}")
    return res
