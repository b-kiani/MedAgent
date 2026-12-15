"""MedAgent-FM data pipeline: cleaning, normalization, harmonization, quality
assessment, anonymization checks and metadata alignment.

Every source dataset is turned into ONE unified manifest schema (see MANIFEST_COLUMNS),
with labels mapped onto a shared CheXpert-style finding space, patient-level splits,
and a QA report. Images are NOT copied: the manifest points at the read-only
/kaggle/input files and normalization happens on the fly (Kaggle's /kaggle/working
disk is ~20 GB).

Supported sources
-----------------
nih        NIH ChestX-ray14 (Kaggle: nih-chest-xrays/data, CC0)
iu         Indiana University chest X-rays + reports (Kaggle: raddar/chest-xrays-indiana-university,
           CC BY-NC-ND 4.0)
mimic_demo MIMIC-IV Clinical Database Demo, 100 patients (PhysioNet open access, ODbL) -> EHR table
mimic_cxr  MIMIC-CXR-JPG + MIMIC-IV (PhysioNet credentialed). LOCAL/INSTITUTIONAL USE ONLY:
           the PhysioNet DUA forbids sharing access with third parties, including online
           platforms; the adapter refuses to run inside a Kaggle kernel.

Usage (Kaggle notebook or local):
    python -m medagent_fm.data.data_pipeline --dataset nih --out /kaggle/working/manifests
    python -m medagent_fm.data.data_pipeline --dataset iu  --out /kaggle/working/manifests --qa-sample 2000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Shared label space (CheXpert-14 + 3 NIH-only findings kept as extras)
# --------------------------------------------------------------------------------------
CORE_FINDINGS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices",
]
EXTRA_FINDINGS = ["Emphysema", "Fibrosis", "Hernia"]
FINDINGS = CORE_FINDINGS + EXTRA_FINDINGS

MANIFEST_COLUMNS = [
    "dataset", "patient_id", "study_id", "image_id", "image_path", "view", "sex", "age",
    "report_findings", "report_impression", "split", "license", "raw_labels", *[f"y_{f}" for f in FINDINGS],
]

NIH_TO_SHARED = {
    "Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Effusion": "Pleural Effusion",
    "Infiltration": "Lung Opacity", "Mass": "Lung Lesion", "Nodule": "Lung Lesion",
    "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax", "Consolidation": "Consolidation",
    "Edema": "Edema", "Emphysema": "Emphysema", "Fibrosis": "Fibrosis",
    "Pleural_Thickening": "Pleural Other", "Hernia": "Hernia", "No Finding": "No Finding",
}

# keyword -> shared finding, applied to IU "Problems"/"MeSH" fields (lower-cased)
IU_KEYWORDS: list[tuple[str, str]] = [
    (r"\bnormal\b", "No Finding"),
    (r"cardiomegaly|heart/enlarged|cardiac shadow/enlarged", "Cardiomegaly"),
    (r"mediastinum/(enlarged|widened)|cardiomediastinal", "Enlarged Cardiomediastinum"),
    (r"opacity|infiltrat|airspace disease", "Lung Opacity"),
    (r"nodule|mass\b|granuloma|lung lesion", "Lung Lesion"),
    (r"edema|pulmonary congestion", "Edema"),
    (r"consolidation", "Consolidation"),
    (r"pneumonia", "Pneumonia"),
    (r"atelectas", "Atelectasis"),
    (r"pneumothorax", "Pneumothorax"),
    (r"pleural effusion|effusion", "Pleural Effusion"),
    (r"pleural thickening|pleura/thicken", "Pleural Other"),
    (r"fracture", "Fracture"),
    (r"catheter|medical device|tube|pacemaker|implanted|surgical instruments|stent", "Support Devices"),
    (r"emphysema|pulmonary emphysema", "Emphysema"),
    (r"fibrosis|cicatrix", "Fibrosis"),
    (r"hernia", "Hernia"),
]

LICENSES = {
    "nih": "CC0 1.0 (NIH Clinical Center via Kaggle nih-chest-xrays/data)",
    "iu": "CC BY-NC-ND 4.0 (Open-i / Indiana University via Kaggle raddar/chest-xrays-indiana-university)",
    "mimic_demo": "ODbL 1.0 (PhysioNet MIMIC-IV Clinical Database Demo)",
    "mimic_cxr": "PhysioNet Credentialed Health Data License 1.5.0 - no redistribution, no online platforms",
}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def walk_files(root: str | Path, pattern: str) -> list[Path]:
    """Recursive glob that follows symlinked directories (Kaggle input mounts may be symlinks)."""
    import fnmatch

    hits = []
    for dirpath, _, files in os.walk(root, followlinks=True):
        hits += [Path(dirpath) / f for f in fnmatch.filter(files, pattern)]
    return sorted(hits)


def find_file(roots: Iterable[str | Path], name_patterns: Iterable[str]) -> Path | None:
    """Return the first file under any root whose name matches one of the glob patterns."""
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for pat in name_patterns:
            hits = walk_files(root, pat)
            if hits:
                return hits[0]
    return None


def default_roots(user_root: str | None) -> list[Path]:
    roots = [Path(user_root)] if user_root else []
    roots += [Path("/kaggle/input"), Path.cwd() / "data"]
    return roots


def patient_split(patient_ids: pd.Series, val: float = 0.1, test: float = 0.2, salt: str = "medagent-fm") -> pd.Series:
    """Deterministic patient-level split from a salted hash (no leakage across splits)."""
    def bucket(pid: str) -> str:
        h = int(hashlib.sha256(f"{salt}:{pid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return "test" if h < test else ("val" if h < test + val else "train")

    return patient_ids.astype(str).map(bucket)


def empty_label_frame(n: int) -> pd.DataFrame:
    return pd.DataFrame(0, index=range(n), columns=[f"y_{f}" for f in FINDINGS], dtype="int8")


def enforce_no_finding_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """If any pathology is positive, 'No Finding' must be 0 (CheXpert convention)."""
    path_cols = [f"y_{f}" for f in FINDINGS if f not in ("No Finding", "Support Devices")]
    any_path = df[path_cols].max(axis=1) > 0
    df.loc[any_path, "y_No Finding"] = 0
    return df


def on_shared_platform() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("COLAB_RELEASE_TAG"))


# --------------------------------------------------------------------------------------
# Adapters -> unified manifest
# --------------------------------------------------------------------------------------
def build_nih(root: str | None) -> pd.DataFrame:
    roots = default_roots(root)
    entry = find_file(roots, ["Data_Entry_2017*.csv"])
    if entry is None:
        raise FileNotFoundError("NIH: Data_Entry_2017.csv not found. Attach Kaggle dataset nih-chest-xrays/data.")
    base = entry.parent
    meta = pd.read_csv(entry)
    meta.columns = [c.strip() for c in meta.columns]

    # index image files once (images_001/images/*.png ... images_012/images/*.png)
    paths = {p.name: str(p) for p in walk_files(base, "*.png")}
    test_list = find_file([base], ["test_list.txt"])
    test_ids = set(Path(test_list).read_text().split()) if test_list else set()

    labels = empty_label_frame(len(meta))
    for i, s in enumerate(meta["Finding Labels"].fillna("")):
        for raw in s.split("|"):
            tgt = NIH_TO_SHARED.get(raw.strip())
            if tgt:
                labels.at[i, f"y_{tgt}"] = 1

    df = pd.DataFrame({
        "dataset": "nih",
        "patient_id": "nih_" + meta["Patient ID"].astype(str),
        "study_id": "nih_" + meta["Patient ID"].astype(str) + "_" + meta["Follow-up #"].astype(str),
        "image_id": meta["Image Index"],
        "image_path": meta["Image Index"].map(paths),
        "view": meta["View Position"].str.upper().map({"PA": "PA", "AP": "AP"}).fillna("OTHER"),
        "sex": meta["Patient Gender"].str.upper().map({"M": "M", "F": "F"}),
        "age": pd.to_numeric(meta["Patient Age"], errors="coerce"),
        "report_findings": None,
        "report_impression": None,
        "license": LICENSES["nih"],
        "raw_labels": meta["Finding Labels"].fillna(""),
    })
    df = pd.concat([df, labels], axis=1)
    # official test split; val carved from train_val at patient level
    split = patient_split(df["patient_id"], val=0.1, test=0.0)
    if test_ids:
        split[df["image_id"].isin(test_ids)] = "test"
        # a patient with any test image goes wholly to test (official list is patient-disjoint)
        test_pat = set(df.loc[split == "test", "patient_id"])
        split[df["patient_id"].isin(test_pat)] = "test"
    else:
        split = patient_split(df["patient_id"])
    df["split"] = split
    return enforce_no_finding_consistency(df)[MANIFEST_COLUMNS]


def map_iu_labels(text: str) -> set[str]:
    t = (text or "").lower()
    found = {tgt for pat, tgt in IU_KEYWORDS if re.search(pat, t)}
    if len(found) > 1:
        found.discard("No Finding")
    return found


def build_iu(root: str | None) -> pd.DataFrame:
    roots = default_roots(root)
    rep_f = find_file(roots, ["indiana_reports.csv"])
    proj_f = find_file(roots, ["indiana_projections.csv"])
    if rep_f is None or proj_f is None:
        raise FileNotFoundError("IU: indiana_reports.csv / indiana_projections.csv not found. "
                                "Attach Kaggle dataset raddar/chest-xrays-indiana-university.")
    reports = pd.read_csv(rep_f)
    proj = pd.read_csv(proj_f)
    base = rep_f.parent
    paths = {p.name: str(p) for p in walk_files(base, "*.png")}
    m = proj.merge(reports, on="uid", how="left")

    labels = empty_label_frame(len(m))
    for i, (prob, mesh) in enumerate(zip(m.get("Problems", ""), m.get("MeSH", ""))):
        for tgt in map_iu_labels(f"{prob};{mesh}"):
            labels.at[i, f"y_{tgt}"] = 1

    view = m["projection"].astype(str).str.lower().map(lambda v: "FRONTAL" if "front" in v else ("LATERAL" if "lat" in v else "OTHER"))
    df = pd.DataFrame({
        "dataset": "iu",
        # IU has one study per uid and no cross-study patient id; uid is the best available grouping
        "patient_id": "iu_" + m["uid"].astype(str),
        "study_id": "iu_" + m["uid"].astype(str),
        "image_id": m["filename"],
        "image_path": m["filename"].map(paths),
        "view": view,
        "sex": None,
        "age": np.nan,
        "report_findings": m.get("findings"),
        "report_impression": m.get("impression"),
        "license": LICENSES["iu"],
        "raw_labels": (m.get("Problems").fillna("") + " || " + m.get("MeSH").fillna("")) if "Problems" in m else "",
    })
    df = pd.concat([df, labels], axis=1)
    df["split"] = patient_split(df["patient_id"])
    return enforce_no_finding_consistency(df)[MANIFEST_COLUMNS]


LAB_LABELS = {  # MIMIC-IV d_labitems.label -> feature name
    "Creatinine": "lab_creatinine", "White Blood Cells": "lab_wbc", "Hemoglobin": "lab_hemoglobin",
    "Lactate": "lab_lactate", "Sodium": "lab_sodium", "Potassium": "lab_potassium",
    "Platelet Count": "lab_platelets", "Urea Nitrogen": "lab_bun",
}


def build_mimic_ehr(root: str | None) -> pd.DataFrame:
    """Admission-level EHR feature table from MIMIC-IV (demo or full) hosp module.

    Output: one row per hadm_id with demographics, LOS, admission type, last lab values
    within the admission, and outcomes (in-hospital mortality, LOS > 7 d).
    """
    roots = default_roots(root)
    pat_f = find_file(roots, ["patients.csv.gz", "patients.csv"])
    adm_f = find_file(roots, ["admissions.csv.gz", "admissions.csv"])
    if pat_f is None or adm_f is None:
        raise FileNotFoundError("MIMIC-IV: patients/admissions tables not found. Attach the MIMIC-IV demo dataset.")
    pats = pd.read_csv(pat_f)
    adm = pd.read_csv(adm_f, parse_dates=["admittime", "dischtime", "deathtime"])
    df = adm.merge(pats[["subject_id", "gender", "anchor_age", "anchor_year"]], on="subject_id", how="left")
    df["age"] = df["anchor_age"] + (df["admittime"].dt.year - df["anchor_year"]).clip(lower=0)
    df["los_days"] = (df["dischtime"] - df["admittime"]).dt.total_seconds() / 86400
    df["y_inhosp_mortality"] = df["hospital_expire_flag"].astype("int8")
    df["y_los_gt7"] = (df["los_days"] > 7).astype("int8")

    lab_f = find_file(roots, ["labevents.csv.gz", "labevents.csv"])
    dict_f = find_file(roots, ["d_labitems.csv.gz", "d_labitems.csv"])
    if lab_f is not None and dict_f is not None:
        d = pd.read_csv(dict_f)
        wanted = d[d["label"].isin(LAB_LABELS)][["itemid", "label"]]
        labs = pd.read_csv(lab_f, usecols=["hadm_id", "itemid", "charttime", "valuenum"], parse_dates=["charttime"])
        labs = labs.dropna(subset=["hadm_id", "valuenum"]).merge(wanted, on="itemid")
        labs["feat"] = labs["label"].map(LAB_LABELS)
        last = (labs.sort_values("charttime").groupby(["hadm_id", "feat"])["valuenum"].last().unstack())
        df = df.merge(last, left_on="hadm_id", right_index=True, how="left")

    keep = ["subject_id", "hadm_id", "admittime", "dischtime", "admission_type", "gender", "age",
            "los_days", "y_inhosp_mortality", "y_los_gt7"] + [c for c in df.columns if c.startswith("lab_")]
    out = df[keep].rename(columns={"gender": "sex"}).copy()
    out["patient_id"] = "mimic_" + out["subject_id"].astype(str)
    out["split"] = patient_split(out["patient_id"])
    out["license"] = LICENSES["mimic_demo"]
    return out


def build_mimic_cxr(root: str | None, allow_shared_platform: bool = False) -> pd.DataFrame:
    """MIMIC-CXR-JPG adapter for credentialed, local/institutional runs only."""
    if on_shared_platform() and not allow_shared_platform:
        raise PermissionError(
            "MIMIC-CXR is PhysioNet credentialed data. The DUA prohibits sharing access with third "
            "parties, including online platforms. Run this adapter on your own/institutional machine.")
    roots = default_roots(root)
    meta_f = find_file(roots, ["mimic-cxr-2.0.0-metadata.csv*"])
    lab_f = find_file(roots, ["mimic-cxr-2.0.0-chexpert.csv*"])
    split_f = find_file(roots, ["mimic-cxr-2.0.0-split.csv*"])
    if not (meta_f and lab_f and split_f):
        raise FileNotFoundError("MIMIC-CXR-JPG metadata/chexpert/split CSVs not found.")
    meta, lab, spl = pd.read_csv(meta_f), pd.read_csv(lab_f), pd.read_csv(split_f)
    m = meta.merge(lab, on=["subject_id", "study_id"], how="left").merge(
        spl[["dicom_id", "split"]], on="dicom_id", how="left")
    base = meta_f.parent
    m["image_path"] = [str(base / "files" / f"p{str(s)[:2]}" / f"p{s}" / f"s{st}" / f"{d}.jpg")
                       for s, st, d in zip(m["subject_id"], m["study_id"], m["dicom_id"])]
    labels = empty_label_frame(len(m))
    for f in CORE_FINDINGS:
        if f in m.columns:
            labels[f"y_{f}"] = (m[f].fillna(0) == 1).astype("int8")  # uncertain(-1)/blank -> 0 (U-zeros)
    df = pd.DataFrame({
        "dataset": "mimic_cxr",
        "patient_id": "mimic_" + m["subject_id"].astype(str),
        "study_id": "mimic_s" + m["study_id"].astype(str),
        "image_id": m["dicom_id"],
        "image_path": m["image_path"],
        "view": m["ViewPosition"].fillna("OTHER").str.upper(),
        "sex": None, "age": np.nan, "report_findings": None, "report_impression": None,
        "license": LICENSES["mimic_cxr"],
        "raw_labels": "",
        "split": m["split"].replace({"validate": "val"}),
    })
    return enforce_no_finding_consistency(pd.concat([df, labels], axis=1))[MANIFEST_COLUMNS]


ADAPTERS: dict[str, Callable[..., pd.DataFrame]] = {
    "nih": build_nih, "iu": build_iu, "mimic_demo": build_mimic_ehr, "mimic_cxr": build_mimic_cxr,
}


# --------------------------------------------------------------------------------------
# Normalization (used on the fly by the training Dataset)
# --------------------------------------------------------------------------------------
def load_and_normalize(path: str, size: int = 224, clip_pct: tuple[float, float] = (0.5, 99.5),
                       pad_to_square: bool = True, return_geometry: bool = False):
    """Read a radiograph -> resize (long side = size) -> percentile clip -> [0,1] -> pad to square.

    Percentiles are computed on the resized, unpadded image (fast; padding excluded).
    Returns HxW float32, plus (orig_w, orig_h, scale, pad_x, pad_y) when return_geometry=True,
    so boxes in original pixel coordinates can be mapped into the model input frame.
    """
    from PIL import Image

    return normalize_image(Image.open(path), size=size, clip_pct=clip_pct, pad_to_square=pad_to_square,
                           return_geometry=return_geometry)


def normalize_image(img, size: int = 224, clip_pct: tuple[float, float] = (0.5, 99.5), pad_to_square: bool = True,
                    return_geometry: bool = False):
    """load_and_normalize for an image already in memory (a PIL image), e.g. a decoded DICOM (data/vindr.py)."""
    from PIL import Image

    if img.mode in ("I;16", "I", "F"):
        a = np.asarray(img, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255.0
        img = Image.fromarray(a.astype(np.uint8))
    elif img.mode != "L":
        img = img.convert("L")
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.asarray(img.resize((nw, nh), Image.BILINEAR), dtype=np.float32)
    lo, hi = np.percentile(small, clip_pct)
    small = np.clip((small - lo) / max(hi - lo, 1e-6), 0, 1)
    px = py = 0
    if pad_to_square:
        out = np.zeros((size, size), dtype=np.float32)
        px, py = (size - nw) // 2, (size - nh) // 2
        out[py:py + nh, px:px + nw] = small
        small = out
    if return_geometry:
        return small, (w, h, scale, px, py)
    return small


# --------------------------------------------------------------------------------------
# Quality assessment + anonymization checks
# --------------------------------------------------------------------------------------
@dataclass
class ImageQA:
    readable: bool
    width: int = 0
    height: int = 0
    mean: float = float("nan")
    std: float = float("nan")
    ahash: str = ""
    near_blank: bool = False
    extreme_aspect: bool = False
    corner_bright_frac: float = 0.0
    possible_burned_in_markers: bool = False


def average_hash(gray: np.ndarray, n: int = 8) -> str:
    from PIL import Image

    small = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((n, n), Image.BILINEAR), dtype=np.float32)
    bits = (small > small.mean()).flatten()
    return "".join("1" if b else "0" for b in bits)


def qa_image(path: str | None) -> ImageQA:
    from PIL import Image

    if not path or not os.path.exists(path):
        return ImageQA(readable=False)
    try:
        img = Image.open(path)
        img.load()
        g = np.asarray(img.convert("L"), dtype=np.float32)
    except Exception:
        return ImageQA(readable=False)
    h, w = g.shape
    c = max(4, int(0.12 * min(h, w)))
    corners = np.concatenate([g[:c, :c].ravel(), g[:c, -c:].ravel(), g[-c:, :c].ravel(), g[-c:, -c:].ravel()])
    bright = float((corners >= 250).mean())
    corner_median = float(np.median(corners))
    return ImageQA(
        readable=True, width=w, height=h, mean=float(g.mean()), std=float(g.std()),
        ahash=average_hash(g), near_blank=bool(g.std() < 5.0), extreme_aspect=bool(max(h, w) / max(min(h, w), 1) > 2.0),
        corner_bright_frac=bright,
        # heuristic only: bright text/laterality markers in corners; NIH/IU are already de-identified
        possible_burned_in_markers=bool(bright > 0.005 and corner_median < 60),
    )


PHI_PATTERNS = {
    "date": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    "phone": r"\b\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b",
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "long_number": r"\b\d{7,}\b",
    "titled_name": r"\b(?:Dr|Mr|Mrs|Ms)\.\s+[A-Z][a-z]+",
}


def scan_report_phi(texts: pd.Series) -> dict[str, int]:
    """Count residual-PHI-like patterns in report text. 'XXXX' is the IU redaction token."""
    out = {k: 0 for k in PHI_PATTERNS}
    out["redaction_tokens_XXXX"] = 0
    for t in texts.dropna().astype(str):
        for k, pat in PHI_PATTERNS.items():
            out[k] += len(re.findall(pat, t))
        out["redaction_tokens_XXXX"] += t.count("XXXX")
    return out


def scan_dicom_phi(paths: Iterable[str], limit: int = 200) -> dict[str, int]:
    """Count populated identifying DICOM tags (only for DICOM sources, e.g. RSNA/VinDr)."""
    try:
        import pydicom
    except ImportError:
        return {"pydicom_missing": 1}
    tags = ["PatientName", "PatientBirthDate", "PatientAddress", "InstitutionName",
            "ReferringPhysicianName", "OtherPatientIDs", "AccessionNumber"]
    counts = {t: 0 for t in tags}
    for i, p in enumerate(paths):
        if i >= limit:
            break
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True)
        except Exception:
            continue
        for t in tags:
            v = getattr(ds, t, None)
            if v not in (None, "", "ANONYMOUS"):
                counts[t] += 1
    return counts


def run_quality_assessment(df: pd.DataFrame, qa_sample: int | None, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    sample = df if (qa_sample is None or qa_sample >= len(df)) else df.sample(qa_sample, random_state=seed)
    qas = [qa_image(p) for p in sample["image_path"]]
    qa_df = pd.DataFrame([q.__dict__ for q in qas], index=sample.index)
    dup_groups = qa_df[qa_df.readable].groupby("ahash").size()
    summary = {
        "images_checked": int(len(qa_df)),
        "unreadable": int((~qa_df.readable).sum()),
        "near_blank": int(qa_df.near_blank.sum()),
        "extreme_aspect": int(qa_df.extreme_aspect.sum()),
        "possible_burned_in_markers": int(qa_df.possible_burned_in_markers.sum()),
        "exact_ahash_duplicate_groups": int((dup_groups > 1).sum()),
        "width_median": float(qa_df.width[qa_df.readable].median()) if qa_df.readable.any() else None,
        "height_median": float(qa_df.height[qa_df.readable].median()) if qa_df.readable.any() else None,
    }
    return qa_df, summary


# --------------------------------------------------------------------------------------
# Metadata alignment checks
# --------------------------------------------------------------------------------------
def alignment_report(df: pd.DataFrame) -> dict:
    rep: dict = {}
    per_patient = df.groupby("patient_id")["split"].nunique()
    rep["patients_in_multiple_splits"] = int((per_patient > 1).sum())  # must be 0 (leakage)
    rep["rows"] = int(len(df))
    rep["patients"] = int(df["patient_id"].nunique())
    rep["missing_image_path"] = int(df["image_path"].isna().sum()) if "image_path" in df else None
    rep["split_counts"] = df["split"].value_counts().to_dict()
    if "sex" in df:
        rep["sex_counts"] = df["sex"].fillna("unknown").value_counts().to_dict()
    if "age" in df:
        a = pd.to_numeric(df["age"], errors="coerce")
        rep["age_missing"] = int(a.isna().sum())
        rep["age_out_of_range"] = int(((a < 0) | (a > 110)).sum())
    if "view" in df:
        rep["view_counts"] = df["view"].fillna("unknown").value_counts().to_dict()
    ycols = [c for c in df.columns if c.startswith("y_")]
    if ycols:
        rep["label_prevalence"] = {c[2:]: round(float(df[c].mean()), 4) for c in ycols}
    return rep


def write_data_card(out_dir: Path, name: str, rep: dict, qa: dict | None, phi: dict | None) -> None:
    lines = [f"# Data card: {name}", "", f"License: {LICENSES.get(name, 'see source')}", "",
             "## Alignment", "```json", json.dumps(rep, indent=2, default=str), "```"]
    if qa:
        lines += ["", "## Image quality (sample)", "```json", json.dumps(qa, indent=2), "```"]
    if phi:
        lines += ["", "## Anonymization scan (report text / DICOM headers)", "```json", json.dumps(phi, indent=2), "```",
                  "", "Pattern counts are screening heuristics, not a de-identification guarantee."]
    (out_dir / f"{name}_data_card.md").write_text("\n".join(lines))


def save_table(df: pd.DataFrame, path_noext: Path) -> Path:
    try:
        df.to_parquet(path_noext.with_suffix(".parquet"), index=False)
        return path_noext.with_suffix(".parquet")
    except Exception:
        df.to_csv(path_noext.with_suffix(".csv"), index=False)
        return path_noext.with_suffix(".csv")


def run(dataset: str, root: str | None, out: str, qa_sample: int | None = 2000, skip_qa: bool = False,
        allow_shared_platform: bool = False) -> dict:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if dataset == "mimic_cxr":
        df = build_mimic_cxr(root, allow_shared_platform=allow_shared_platform)
    else:
        df = ADAPTERS[dataset](root)
    manifest_path = save_table(df, out_dir / f"{dataset}_manifest")
    rep = alignment_report(df)
    qa_summary, phi = None, None
    if "image_path" in df.columns and not skip_qa:
        qa_df, qa_summary = run_quality_assessment(df, qa_sample)
        save_table(qa_df.reset_index(names="row"), out_dir / f"{dataset}_image_qa")
    if "report_findings" in df.columns and df["report_findings"].notna().any():
        per_study = df.drop_duplicates("study_id")  # several images share one report
        phi = scan_report_phi(pd.concat([per_study["report_findings"], per_study["report_impression"]]))
    if rep["patients_in_multiple_splits"]:
        raise RuntimeError(f"{dataset}: {rep['patients_in_multiple_splits']} patients leak across splits")
    write_data_card(out_dir, dataset, rep, qa_summary, phi)
    result = {"dataset": dataset, "manifest": str(manifest_path), "alignment": rep, "image_qa": qa_summary, "phi_scan": phi}
    (out_dir / f"{dataset}_report.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--root", default=None, help="dataset root; default searches /kaggle/input and ./data")
    ap.add_argument("--out", default="/kaggle/working/manifests")
    ap.add_argument("--qa-sample", type=int, default=2000, help="images to QA; -1 = all")
    ap.add_argument("--skip-qa", action="store_true")
    ap.add_argument("--allow-shared-platform", action="store_true",
                    help="override the MIMIC-CXR platform guard (only if your DUA/IRB explicitly permits it)")
    a = ap.parse_args(argv)
    res = run(a.dataset, a.root, a.out, None if a.qa_sample == -1 else a.qa_sample, a.skip_qa, a.allow_shared_platform)
    print(json.dumps({k: v for k, v in res.items() if k != "alignment"}, indent=2, default=str))
    print("patients:", res["alignment"]["patients"], "rows:", res["alignment"]["rows"],
          "leakage:", res["alignment"]["patients_in_multiple_splits"])


if __name__ == "__main__":
    sys.exit(main())
