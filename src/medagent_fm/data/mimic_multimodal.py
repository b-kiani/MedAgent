"""MIMIC-CXR-JPG + report indication + MIMIC-IV EHR, aligned per chest X-ray, for LOCAL / INSTITUTIONAL use.

PhysioNet credentialed data: the data use agreement forbids sharing the data or access to it, including
uploading it to online platforms (Kaggle, Colab, cloud notebooks you do not control). Everything here runs
on your own machine and writes only to directories you choose.

Leakage rules built in:
- CheXpert labels are extracted from the report's FINDINGS / IMPRESSION. Only the INDICATION / HISTORY /
  REASON FOR EXAM sections (written when the exam was ordered) are used as the text modality.
- EHR values must be measured BEFORE the X-ray: the last value of each lab within --lab-window-h hours
  before the study date/time (MIMIC-CXR and MIMIC-IV share each patient's date shift).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_pipeline as dp

CHEXPERT_14 = list(dp.CORE_FINDINGS)
INDICATION_HEADERS = ("INDICATION", "HISTORY", "CLINICAL HISTORY", "REASON FOR EXAMINATION", "REASON FOR EXAM",
                      "CLINICAL INFORMATION", "CLINICAL INDICATION")
_HEADER = re.compile(r"^\s*([A-Z][A-Z /&()-]{2,40}):", re.M)


def frontal_cohort(cxr_root: str, check_files: bool = False) -> pd.DataFrame:
    """Unified MIMIC-CXR-JPG manifest (official split, CheXpert labels, U-zeros), PA/AP only, with study time."""
    m = dp.build_mimic_cxr(cxr_root)
    m = m[m["view"].isin(["PA", "AP"])].reset_index(drop=True)
    meta_f = dp.find_file(dp.default_roots(cxr_root), ["mimic-cxr-2.0.0-metadata.csv*"])
    meta = pd.read_csv(meta_f, usecols=["dicom_id", "subject_id", "study_id", "StudyDate", "StudyTime"])
    t = meta["StudyTime"].fillna(0).astype(float).astype(int).astype(str).str.zfill(6)
    meta["study_dt"] = pd.to_datetime(meta["StudyDate"].astype(int).astype(str) + t, format="%Y%m%d%H%M%S", errors="coerce")
    m = m.merge(meta[["dicom_id", "subject_id", "study_id", "study_dt"]].rename(columns={"study_id": "study_num"}),
                left_on="image_id", right_on="dicom_id", how="left").drop(columns=["dicom_id"])
    if check_files:
        ok = m["image_path"].map(lambda p: Path(p).exists())
        m = m[ok].reset_index(drop=True)
    return m


def extract_indication(report: str) -> str:
    """Text of the order-time sections (indication / history / reason for exam); '' if none."""
    if not report:
        return ""
    heads = [(mt.start(), mt.end(), mt.group(1).strip().upper()) for mt in _HEADER.finditer(report)]
    parts = []
    for k, (s, e, h) in enumerate(heads):
        if h in INDICATION_HEADERS:
            end = heads[k + 1][0] if k + 1 < len(heads) else len(report)
            parts.append(report[e:end])
    txt = " ".join(" ".join(p.split()) for p in parts)
    txt = re.sub(r"_{2,}", " ", txt)  # de-identification placeholders
    return " ".join(txt.split()).strip()


def load_indications(reports: str, cohort: pd.DataFrame) -> pd.Series:
    """Indication text per study_num, from the MIMIC-CXR reports (zip or extracted 'files/' tree)."""
    want = {(int(s), int(st)) for s, st in zip(cohort["subject_id"], cohort["study_num"])}
    out: dict[int, str] = {}
    pat = re.compile(r"p(\d+)/s(\d+)\.txt$")
    if str(reports).endswith(".zip"):
        with zipfile.ZipFile(reports) as z:
            for name in z.namelist():
                mt = pat.search(name)
                if mt and (int(mt.group(1)), int(mt.group(2))) in want:
                    out[int(mt.group(2))] = extract_indication(io.TextIOWrapper(z.open(name), encoding="utf-8", errors="ignore").read())
    else:
        root = Path(reports)
        for s, st in want:
            f = root / f"p{str(s)[:2]}" / f"p{s}" / f"s{st}.txt"
            if not f.exists():
                hits = list(root.glob(f"**/p{s}/s{st}.txt"))
                f = hits[0] if hits else None
            if f is not None:
                out[st] = extract_indication(f.read_text(errors="ignore"))
    return cohort["study_num"].map(out).fillna("")


def resolve_lab_items(d_labitems: pd.DataFrame) -> dict[int, str]:
    """itemid -> feature name for the configured labs (blood specimens when the fluid column exists)."""
    d = d_labitems[d_labitems["label"].isin(dp.LAB_LABELS)]
    if "fluid" in d.columns:
        d = d[d["fluid"].astype(str).str.lower().eq("blood")]
    return {int(i): dp.LAB_LABELS[l] for i, l in zip(d["itemid"], d["label"])}


def ehr_before_study(iv_root: str, cohort: pd.DataFrame, window_h: float = 48.0, chunksize: int = 5_000_000,
                     log=print) -> tuple[pd.DataFrame, dict]:
    """Demographics at study time + last value of each lab in [study_dt - window_h, study_dt)."""
    roots = dp.default_roots(iv_root)
    pat_f = dp.find_file(roots, ["patients.csv.gz", "patients.csv"])
    lab_f = dp.find_file(roots, ["labevents.csv.gz", "labevents.csv"])
    dict_f = dp.find_file(roots, ["d_labitems.csv.gz", "d_labitems.csv"])
    if pat_f is None:
        raise FileNotFoundError("MIMIC-IV hosp/patients.csv.gz not found under --mimic-iv")
    pats = pd.read_csv(pat_f, usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    df = cohort[["subject_id", "study_dt"]].copy()
    df["row"] = np.arange(len(df))
    df = df.merge(pats, on="subject_id", how="left")
    df["age"] = (df["anchor_age"] + (df["study_dt"].dt.year - df["anchor_year"])).clip(lower=18, upper=91)
    df["sex"] = df["gender"].map({"M": 1.0, "F": 0.0})
    info = {"patients_matched": float(df["anchor_age"].notna().mean())}
    feats = sorted(set(dp.LAB_LABELS.values()))
    if lab_f is not None and dict_f is not None:
        items = resolve_lab_items(pd.read_csv(dict_f))
        info["lab_itemids"] = {str(k): v for k, v in items.items()}
        log(f"lab itemids used: {items}")
        subj = set(cohort["subject_id"].dropna().astype(int))
        keep = []
        for ch in pd.read_csv(lab_f, usecols=["subject_id", "itemid", "charttime", "valuenum"], chunksize=chunksize):
            ch = ch[ch["itemid"].isin(items) & ch["subject_id"].isin(subj) & ch["valuenum"].notna()]
            if len(ch):
                keep.append(ch)
        labs = pd.concat(keep) if keep else pd.DataFrame(columns=["subject_id", "itemid", "charttime", "valuenum"])
        labs["charttime"] = pd.to_datetime(labs["charttime"])
        labs["feat"] = labs["itemid"].map(items)
        left = df[["row", "subject_id", "study_dt"]].dropna().sort_values("study_dt")
        left["subject_id"] = left["subject_id"].astype("int64")
        for f in feats:
            r = labs[labs["feat"] == f][["subject_id", "charttime", "valuenum"]].sort_values("charttime")
            r["subject_id"] = r["subject_id"].astype("int64")
            if not len(r):
                df[f] = np.nan
                continue
            # strictly before the study: allow_exact_matches=False; within the window: tolerance
            mm = pd.merge_asof(left, r, left_on="study_dt", right_on="charttime", by="subject_id", direction="backward",
                               tolerance=pd.Timedelta(hours=window_h), allow_exact_matches=False)
            df = df.drop(columns=[f], errors="ignore").merge(mm[["row", "valuenum"]].rename(columns={"valuenum": f}), on="row", how="left")
        info["lab_available_frac"] = {f: float(df[f].notna().mean()) for f in feats if f in df}
    else:
        for f in feats:
            df[f] = np.nan
        info["labs"] = "labevents/d_labitems not found"
    return df.sort_values("row").reset_index(drop=True)[["row", "age", "sex", *feats]], info
