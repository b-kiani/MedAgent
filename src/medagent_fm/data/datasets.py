"""PyTorch datasets over the unified manifest produced by data_pipeline.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .data_pipeline import FINDINGS, load_and_normalize

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_manifest(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


class CXRDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, size: int = 224, labels: list[str] | None = None,
                 augment: bool = False, frontal_only: bool = True, with_text: bool = False):
        df = manifest[(manifest["split"] == split) & manifest["image_path"].notna()]
        if frontal_only and "view" in df:
            df = df[df["view"].isin(["PA", "AP", "FRONTAL"])]
        self.df = df.reset_index(drop=True)
        self.labels = labels or FINDINGS
        self.size, self.augment, self.with_text = size, augment, with_text
        self.y = self.df[[f"y_{l}" for l in self.labels]].to_numpy(dtype=np.float32)
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.df)

    def pos_weight(self) -> torch.Tensor:
        p = self.y.mean(0).clip(1e-4, 1 - 1e-4)
        return torch.tensor((1 - p) / p, dtype=torch.float32).clamp(max=50)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = load_and_normalize(row["image_path"], size=self.size)
        x = torch.from_numpy(img).unsqueeze(0).repeat(3, 1, 1)
        if self.augment:
            if torch.rand(1) < 0.5:  # small affine jitter; no horizontal flip (laterality matters in CXR)
                dx, dy = (torch.randint(-8, 9, (2,))).tolist()
                x = torch.roll(x, shifts=(dy, dx), dims=(1, 2))
            x = x * (0.9 + 0.2 * torch.rand(1)) + 0.05 * (torch.rand(1) - 0.5)
            x = x.clamp(0, 1)
        x = (x - self.mean) / self.std
        item = {"image": x, "y": torch.from_numpy(self.y[i]), "patient_id": row["patient_id"]}
        if self.with_text:
            item["text"] = " ".join(str(t) for t in (row.get("report_findings"), row.get("report_impression")) if isinstance(t, str))
        return item
