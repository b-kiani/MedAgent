"""VinDr-CXR from the Kaggle "VinBigData Chest X-ray Abnormalities Detection" competition, used as an external test.

Only the competition's own DICOMs are read; no community re-encodings. The labelled part (train/, 15,000 PA
radiographs from two Vietnamese hospitals) is a test set here: nothing is trained or tuned on it. Each image was read
independently by 3 of 17 radiologists, who drew a box for every finding they saw.

The competition rules allow non-commercial research use and forbid redistributing the data, so decoded images and
per-image labels stay in the scratch cache (/tmp). Only aggregate tables and figures go to the notebook output.

Image preprocessing matches the NIH PNGs as closely as a DICOM allows: VOI LUT (window) if the file has one,
MONOCHROME1 inverted, min-max to 8 bit, then exactly the NIH path (data_pipeline.normalize_image: long side to the
model size, 0.5-99.5 percentile clip, pad to square), so boxes map into the model frame with the same geometry.
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .data_pipeline import normalize_image

VINDR_CLASSES = ["Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "ILD",
                 "Infiltration", "Lung Opacity", "Nodule/Mass", "Other lesion", "Pleural effusion",
                 "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis"]
NO_FINDING = "No finding"
# VinDr finding <- NIH output(s); Nodule/Mass takes max(Mass, Nodule). Unmapped VinDr findings (aortic enlargement,
# calcification, ILD, lung opacity, other lesion) and NIH-only outputs (pneumonia, edema, emphysema, hernia) are left out.
VINDR_FROM_NIH = {"Atelectasis": ["Atelectasis"], "Cardiomegaly": ["Cardiomegaly"], "Consolidation": ["Consolidation"],
                  "Infiltration": ["Infiltration"], "Nodule/Mass": ["Mass", "Nodule"], "Pleural effusion": ["Effusion"],
                  "Pleural thickening": ["Pleural_Thickening"], "Pneumothorax": ["Pneumothorax"],
                  "Pulmonary fibrosis": ["Fibrosis"]}


def find_vindr(roots=("/kaggle/input",)) -> Path | None:
    """Folder holding the competition's train.csv (columns image_id, class_name, rad_id) and train/."""
    for r in roots:
        r = Path(r)
        if not r.exists():
            continue
        hits = [f for pat in ("train.csv", "*/train.csv", "*/*/train.csv", "*/*/*/train.csv") for f in sorted(r.glob(pat))]
        for f in hits:
            try:
                cols = pd.read_csv(f, nrows=2).columns
            except Exception:
                continue
            if {"image_id", "class_name", "rad_id"} <= set(cols) and (f.parent / "train").is_dir():
                return f.parent
    return None


def _parse_age(s) -> float:
    m = re.match(r"\s*0*(\d+)\s*([YMWD]?)", str(s or ""))
    if not m:
        return float("nan")
    v, unit = float(m.group(1)), (m.group(2) or "Y")
    v = {"Y": v, "M": v / 12, "W": v / 52, "D": v / 365}[unit]
    return v if 0 < v < 110 else float("nan")


def read_dicom(path: str):
    """DICOM -> 8-bit PIL image (VOI LUT applied, MONOCHROME1 inverted) and a few header fields."""
    import pydicom
    from PIL import Image

    try:
        from pydicom.pixels import apply_voi_lut  # pydicom >= 3
    except ImportError:  # pragma: no cover - pydicom 2.x
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array
    voi = False
    try:
        if "WindowCenter" in ds or "VOILUTSequence" in ds:
            arr = apply_voi_lut(arr, ds)
            voi = True
    except Exception:
        voi = False
    arr = np.asarray(arr, dtype=np.float32)
    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photometric == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = float(arr.min()), float(arr.max())
    u8 = ((arr - lo) / max(hi - lo, 1e-6) * 255.0).round().astype(np.uint8)
    meta = {"sex": str(getattr(ds, "PatientSex", "") or "").strip().upper()[:1], "age": _parse_age(getattr(ds, "PatientAge", "")),
            "manufacturer": str(getattr(ds, "Manufacturer", "") or "").strip(), "photometric": photometric,
            "rows": int(arr.shape[0]), "cols": int(arr.shape[1]), "voi_lut": voi}
    return Image.fromarray(u8, mode="L"), meta


def _work(args):
    i, path, sizes = args
    try:
        img, meta = read_dicom(path)
        outs = {}
        for s in sizes:
            x, geo = normalize_image(img, size=s, return_geometry=True)
            outs[s] = ((x * 255).round().astype(np.uint8), geo)
        return i, outs, meta, True
    except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the cache
        return i, {s: (np.zeros((s, s), np.uint8), (0, 0, 0.0, 0, 0)) for s in sizes}, {"error": repr(e)[:200]}, False


def build_dicom_cache(paths: list[str], prefixes: dict[int, Path], workers: int | None = None, chunksize: int = 8,
                      log=print, log_every: int = 1000) -> pd.DataFrame:
    """Decode each DICOM once and write one uint8 memmap cache per size (open_cache format). Returns the header table.

    The meta.json of each size is written last, so a reader that polls for it sees a complete cache.
    """
    sizes = sorted(prefixes)
    n = len(paths)
    mms, geos = {}, {}
    for s, pref in prefixes.items():
        Path(pref).parent.mkdir(parents=True, exist_ok=True)
        mms[s] = np.lib.format.open_memmap(str(pref) + ".npy", mode="w+", dtype=np.uint8, shape=(n, s, s))
        geos[s] = np.zeros((n, 5), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    metas = [None] * n
    workers = workers or os.cpu_count() or 2
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (i, outs, meta, good) in enumerate(ex.map(_work, ((i, p, sizes) for i, p in enumerate(paths)), chunksize=chunksize)):
            for s, (img, g) in outs.items():
                mms[s][i] = img
                geos[s][i] = g
            ok[i] = good
            metas[i] = meta
            if log_every and (k + 1) % log_every == 0:
                log(f"  vindr cached {k + 1}/{n}")
    for s, pref in prefixes.items():
        mms[s].flush()
        np.save(str(pref) + "_geometry.npy", geos[s])
        np.save(str(pref) + "_ok.npy", ok)
        Path(str(pref) + "_meta.json").write_text(json.dumps({"n": n, "size": s, "failed": int((~ok).sum())}))
    return pd.DataFrame(metas)


def read_annotations(train_csv: str | Path, image_ids: list[str] | None = None):
    """Reader votes and boxes from the competition's train.csv.

    Returns (image_ids, votes, n_readers, boxes): votes[i, c] = number of distinct radiologists who marked
    VINDR_CLASSES[c] on image i; boxes has one row per (image, class, radiologist, box) with x, y, w, h in original
    pixels and `row` = the image's index in image_ids.
    """
    df = pd.read_csv(train_csv)
    if image_ids is None:
        image_ids = sorted(df["image_id"].unique().tolist())
    pos = pd.Series(np.arange(len(image_ids)), index=image_ids)
    df = df[df["image_id"].isin(pos.index)].copy()
    df["row"] = pos.loc[df["image_id"]].to_numpy()
    n_readers = df.groupby("row")["rad_id"].nunique().reindex(range(len(image_ids)), fill_value=0).to_numpy()
    votes = np.zeros((len(image_ids), len(VINDR_CLASSES)), dtype=np.int16)
    f = df[df["class_name"].isin(VINDR_CLASSES)]
    g = f.groupby(["row", "class_name"])["rad_id"].nunique()
    for (r, c), v in g.items():
        votes[r, VINDR_CLASSES.index(c)] = v
    b = f.dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    boxes = pd.DataFrame({"row": b["row"].to_numpy(), "image_id": b["image_id"].to_numpy(), "vindr_class": b["class_name"].to_numpy(),
                          "rad_id": b["rad_id"].to_numpy(), "x": b["x_min"].to_numpy(float), "y": b["y_min"].to_numpy(float),
                          "w": (b["x_max"] - b["x_min"]).to_numpy(float), "h": (b["y_max"] - b["y_min"]).to_numpy(float)})
    return list(image_ids), votes, n_readers, boxes.reset_index(drop=True)


def reader_marks(train_csv: str | Path, image_ids: list[str]):
    """Per-reader calls: rad[i] = the image's readers (sorted rad_id), marks[i, k, c] = reader k marked class c.

    Only images with exactly 3 readers get ok[i] = True (the competition's training images all should).
    """
    df = pd.read_csv(train_csv, usecols=["image_id", "class_name", "rad_id"])
    pos = pd.Series(np.arange(len(image_ids)), index=image_ids)
    df = df[df["image_id"].isin(pos.index)]
    rad = np.full((len(image_ids), 3), "", dtype=object)
    marks = np.zeros((len(image_ids), 3, len(VINDR_CLASSES)), dtype=bool)
    ok = np.zeros(len(image_ids), dtype=bool)
    cidx = {c: j for j, c in enumerate(VINDR_CLASSES)}
    for img, g in df.groupby("image_id"):
        i = int(pos[img])
        readers = sorted(g["rad_id"].astype(str).unique())
        if len(readers) != 3:
            continue
        ok[i] = True
        rad[i] = readers
        for r, c in zip(g["rad_id"].astype(str), g["class_name"]):
            if c in cidx:
                marks[i, readers.index(r), cidx[c]] = True
    return rad, marks, ok


def mapped_targets(votes: np.ndarray, rule: str = "majority") -> tuple[np.ndarray, list[str]]:
    """Binary labels for the VinDr findings that have an NIH counterpart. rule: any (>=1 reader), majority (>=2), unanimous (3)."""
    k = {"any": 1, "majority": 2, "unanimous": 3}[rule]
    names = list(VINDR_FROM_NIH)
    cols = [VINDR_CLASSES.index(n) for n in names]
    return (votes[:, cols] >= k).astype(int), names


def map_nih_scores(p: np.ndarray, nih_labels: list[str], names: list[str] | None = None) -> np.ndarray:
    """NIH-output probabilities -> VinDr finding scores (max over the source outputs)."""
    names = names or list(VINDR_FROM_NIH)
    return np.stack([p[:, [nih_labels.index(s) for s in VINDR_FROM_NIH[n]]].max(1) for n in names], 1)
