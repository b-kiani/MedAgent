#!/usr/bin/env python
"""Notebook 11: analyses requested by two pre-submission reviews (GPU T4 x2, internet on).

    python scripts/run_revision.py --src <nb01>/results --tuned <nb04>/results --finalized <nb05>/results \
        --vindr-root <competition folder> --out /kaggle/working/results

Models: the tuned ConvNeXt-T at 320 px and the Stage A ConvNeXt-T at 224 px (three-seed ensembles). Every threshold,
temperature and candidate deferral threshold comes from NIH validation; nothing is tuned on a test set.

T33  Operating points at the frozen NIH-validation (Youden) thresholds, per finding, on NIH test (14 findings and the
     nine VinDr-mapped findings), IU (mapped findings) and VinDr (majority reference): confusion counts, sensitivity,
     specificity, PPV, NPV, alert rate, false negatives and false positives per 100 examinations, cluster-bootstrap CIs.
     A mapped finding with two NIH sources (nodule/mass, lung lesion) is called when either output exceeds its own
     threshold.
T34  Calibration intercept (calibration-in-the-large) and slope per finding, raw and NIH-validation temperature-scaled,
     with ECE; T34b reliability bins (10 equal-count bins) for the plots.
T35  VinDr reference strictness on one finding set (the eight findings other than atelectasis): any reader, majority,
     unanimous with non-unanimous images counted negative, and unanimous with those images excluded.
T36  Reader agreement (Fleiss kappa per finding) and confusion counts at the matched operating points; T28d is
     recomputed (reader operating point and the matching model point re-estimated in every bootstrap resample).
T37  VinDr age bands: change in the AUROC gap between <40 and >=60 years after reweighting to the pooled case mix,
     with a joint bootstrap CI (images with a recorded age only).
T38  Deferral with pre-specified targets: one image per patient (the patient's first examination in the set),
     candidate thresholds fixed from NIH validation scores, targets fixed below (not derived from any evaluation set),
     losses = critical-finding miss (primary) and per-case error; designs: NIH validation -> NIH test, n labelled NIH test
     patients, n labelled VinDr images. Counts of attempted, certified and violated splits are reported.
T39  Saliency statistics: paired hit-rate differences vs Grad-CAM with cluster-bootstrap CIs (NIH: patient; VinDr:
     image), exact McNemar and Holm P within each dataset's family; occlusion wins, ties and losses; a position
     baseline (the mean location of the finding's other boxes); the VinDr pointing game under a single-reader box rule;
     and the cross-dataset difference in (IG - Grad-CAM) on the six findings boxed in both datasets.
Examples  Four NIH test radiographs with expert boxes (one per finding, drawn at random with a fixed seed): raw image,
     model input, saliency maps, probabilities, thresholds and the deferral decision (examples/examples_nih.npz).

VinDr data stay in the scratch cache (competition rules: no redistribution); only aggregate tables leave the run.
NIH ChestX-ray14 is public, so the four NIH example images are saved. Research code; not for clinical use.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_external_vindr as rev  # noqa: E402
import run_extras as rx  # noqa: E402
import run_finalize as fin  # noqa: E402
import run_open_experiments as roe  # noqa: E402
from medagent_fm.agents.conformal import hb_pvalue  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data import vindr as vd  # noqa: E402
from medagent_fm.data.cache import box_to_input_frame, gpu_prep, open_cache  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import IU_FROM_NIH, NIH_LABELS, sigmoid, youden_threshold  # noqa: E402
from medagent_fm.eval.metrics import WeightedAUC, expected_calibration_error, patient_boot_weights  # noqa: E402
from medagent_fm.models.classifier import cam_target_layer  # noqa: E402
from medagent_fm.xai.benchmark import load_test_boxes, mcnemar_exact  # noqa: E402
from medagent_fm.xai.methods import make_method  # noqa: E402

T0 = time.time()
WORKER = ""
ENC = "convnext_tiny"
NAMES = list(vd.VINDR_FROM_NIH)
# ---- pre-specified before the run (reviews: targets and candidate thresholds must not depend on evaluation data)
CRITICAL = {"Pneumothorax": ["Pneumothorax"], "Pleural effusion": ["Effusion"], "Consolidation": ["Consolidation"],
            "Nodule/Mass": ["Mass", "Nodule"]}
TARGETS = {("critical miss", "NIH"): (0.10, 0.05), ("critical miss", "VinDr"): (0.10, 0.05),
           ("case error", "NIH"): (0.30, 0.25), ("case error", "VinDr"): (0.20, 0.15)}
SCORES = ("mean binary entropy", "min threshold margin (ours)")
N_GRID, DELTA = 20, 0.1
EXAMPLE_FINDINGS = ("Pneumothorax", "Cardiomegaly", "Effusion", "Nodule")
EXAMPLE_SEED = 2026
TIE_TOL = 1e-3
COMMON_BOXED = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Effusion": "Pleural effusion",
                "Infiltration": "Infiltration", "Mass": "Nodule/Mass", "Nodule": "Nodule/Mass", "Pneumothorax": "Pneumothorax"}
XAI_SPECS = ["convnext_tiny", "densenet121", "vit_base", "dinov2_vitb14"]
VIT = ("vit_base", "dinov2_vitb14")
NIH_XAI_NAME = {"stageA_convnext_tiny": "convnext_tiny", "stageA_densenet121": "densenet121", "stageA_vit_base": "vit_base",
                "stageA_dinov2_vitb14": "dinov2_vitb14"}


def log(*m):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *m, flush=True)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ============================================================================== models and predictions
def tuned_size(a) -> int:
    return int(fin.tuned_params(a)["img_size"])


def model_dirs(a) -> dict:
    return {f"tuned{tuned_size(a)}": (fin.run_dirs(a, "tuned"), tuned_size(a)),
            "stageA_convnext_tiny": (fin.run_dirs(a, "stage_a"), a.img_size)}


def load_preds(dirs: list[Path]) -> dict:
    Z = [np.load(d / "preds.npz") for d in dirs]
    z0 = Z[0]
    P = {k: np.stack([sigmoid(z[f"{k}_logits"].astype(np.float32)) for z in Z]) for k in ("val", "test", "iu")}
    out = {"val_seeds": P["val"], "test_seeds": P["test"], "iu_seeds": P["iu"], "val": P["val"].mean(0), "test": P["test"].mean(0),
           "iu": P["iu"].mean(0), "yv": z0["val_y"].astype(int), "yt": z0["test_y"].astype(int), "yi": z0["iu_y"].astype(int),
           "iu_names": [str(x) for x in z0["iu_label_names"]], "val_rows": z0["val_rows"], "test_rows": z0["test_rows"]}
    out["thr"] = np.array([youden_threshold(out["yv"][:, k], out["val"][:, k]) for k in range(len(NIH_LABELS))])
    return out


def vindr_seed_probs(a, group: str, ok: np.ndarray) -> np.ndarray | None:
    fs = sorted(rev.pred_dir(a).glob(f"{group}_*.npy"))
    if not fs:
        return None
    return np.stack([sigmoid(np.load(f).astype(np.float32))[ok] for f in fs])


def first_image_per_patient(nih: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Positions (into `rows`) of each patient's first examination (lowest follow-up number) among `rows`."""
    sub = nih.iloc[rows]
    fu = pd.to_numeric(sub["study_id"].astype(str).str.rsplit("_", n=1).str[-1], errors="coerce").fillna(0).to_numpy()
    d = pd.DataFrame({"pos": np.arange(len(rows)), "pid": sub["patient_id"].to_numpy(), "fu": fu})
    return np.sort(d.sort_values(["pid", "fu", "pos"], kind="stable").groupby("pid", sort=False)["pos"].first().to_numpy())


# ============================================================================== finding specifications
def nih14_spec():
    return [(lab, [k]) for k, lab in enumerate(NIH_LABELS)]


def mapped_spec(mapping: dict, names: list[str]):
    return [(n, [NIH_LABELS.index(s) for s in mapping[n]]) for n in names]


def calls_scores(p: np.ndarray, thr: np.ndarray, spec) -> tuple[np.ndarray, np.ndarray]:
    """Binary calls at the frozen thresholds and the matching scores (max over source outputs)."""
    calls = np.stack([(p[:, s] >= thr[s]).any(1) for _, s in spec], 1)
    score = np.stack([p[:, s].max(1) for _, s in spec], 1)
    return calls, score


def iu_targets(P: dict, min_pos: int):
    names = P["iu_names"]
    keep = [t for t in IU_FROM_NIH if t in names and min_pos <= P["yi"][:, names.index(t)].sum() <= len(P["yi"]) - min_pos]
    return keep, np.stack([P["yi"][:, names.index(t)] for t in keep], 1)


def nih_mapped_y(y14: np.ndarray, mapping: dict, names: list[str]) -> np.ndarray:
    return np.stack([y14[:, [NIH_LABELS.index(s) for s in mapping[n]]].max(1) for n in names], 1).astype(int)


# ============================================================================== T33 operating points
def _boot_chunks(groups, n_boot, seed, chunk=100):
    gen = patient_boot_weights(groups, n_boot, seed)
    buf = []
    for w in gen:
        buf.append(w.astype(np.float32))
        if len(buf) == chunk:
            yield np.stack(buf)
            buf = []
    if buf:
        yield np.stack(buf)


def operating_points(calls, y, groups, names, n_boot, seed) -> list[dict]:
    calls, y = np.asarray(calls, bool), np.asarray(y, bool)
    n = len(y)
    ind = {"tp": calls & y, "fp": calls & ~y, "fn": ~calls & y, "tn": ~calls & ~y}
    stats = {k: [] for k in ("sens", "spec", "ppv", "npv", "alert", "fn100", "fp100")}
    for W in _boot_chunks(groups, n_boot, seed):
        c = {k: W @ v.astype(np.float32) for k, v in ind.items()}
        tot = W.sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            stats["sens"].append(c["tp"] / (c["tp"] + c["fn"]))
            stats["spec"].append(c["tn"] / (c["tn"] + c["fp"]))
            stats["ppv"].append(c["tp"] / (c["tp"] + c["fp"]))
            stats["npv"].append(c["tn"] / (c["tn"] + c["fn"]))
            stats["alert"].append((c["tp"] + c["fp"]) / tot)
            stats["fn100"].append(100 * c["fn"] / tot)
            stats["fp100"].append(100 * c["fp"] / tot)
    B = {k: np.concatenate(v) for k, v in stats.items()}
    cnt = {k: v.sum(0) for k, v in ind.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        pt = {"sens": cnt["tp"] / (cnt["tp"] + cnt["fn"]), "spec": cnt["tn"] / (cnt["tn"] + cnt["fp"]),
              "ppv": cnt["tp"] / (cnt["tp"] + cnt["fp"]), "npv": cnt["tn"] / (cnt["tn"] + cnt["fn"]),
              "alert": (cnt["tp"] + cnt["fp"]) / n, "fn100": 100 * cnt["fn"] / n, "fp100": 100 * cnt["fp"] / n}
    rows = []
    for j, name in enumerate(names):
        r = {"finding": name, "n": n, "n_pos": int(y[:, j].sum()), "prevalence": float(y[:, j].mean()),
             **{k.upper(): int(cnt[k][j]) for k in ("tp", "fp", "fn", "tn")}}
        for k in pt:
            r[k] = float(pt[k][j])
            r[f"{k}_lo"], r[f"{k}_hi"] = (float(np.nanpercentile(B[k][:, j], 2.5)), float(np.nanpercentile(B[k][:, j], 97.5)))
        rows.append(r)
    mean = {"finding": "mean over findings", "n": n, "n_pos": int(y.sum()), "prevalence": float(y.mean())}
    for k in pt:
        mean[k] = float(np.nanmean(pt[k]))
        bm = np.nanmean(B[k], 1)
        mean[f"{k}_lo"], mean[f"{k}_hi"] = float(np.nanpercentile(bm, 2.5)), float(np.nanpercentile(bm, 97.5))
    rows.append(mean)
    return rows


def t33(a, MP: dict, nih: pd.DataFrame, iu_groups, V: dict | None, out: Path) -> pd.DataFrame:
    pid = nih["patient_id"].to_numpy()
    res = []
    for m, P in MP.items():
        thr = P["thr"]
        g_t = pid[P["test_rows"]]
        sets = []
        c, _ = calls_scores(P["test"], thr, nih14_spec())
        sets.append(("NIH test", "14 NIH findings", c, P["yt"], g_t, NIH_LABELS))
        c, _ = calls_scores(P["test"], thr, mapped_spec(vd.VINDR_FROM_NIH, NAMES))
        sets.append(("NIH test", "9 VinDr-mapped findings", c, nih_mapped_y(P["yt"], vd.VINDR_FROM_NIH, NAMES), g_t, NAMES))
        keep, yi = iu_targets(P, a.min_pos_iu)
        c, _ = calls_scores(P["iu"], thr, mapped_spec(IU_FROM_NIH, keep))
        sets.append(("IU", f"{len(keep)} IU-mapped findings", c, yi, iu_groups if iu_groups is not None else np.arange(len(yi)), keep))
        if V is not None and m in V["models"]:
            c, _ = calls_scores(V["models"][m].mean(0), thr, mapped_spec(vd.VINDR_FROM_NIH, NAMES))
            cols = V["cols"]
            sets.append(("VinDr", f"{len(cols)} findings, majority of 3 readers", c[:, cols], V["yM"][:, cols], np.arange(len(V["yM"])),
                         [NAMES[j] for j in cols]))
        for dset, fset, c, y, g, names in sets:
            for r in operating_points(c, y, g, names, a.n_boot, 33):
                res.append({"model": m, "dataset": dset, "finding_set": fset, "threshold_source": "NIH validation, Youden", **r})
        log(f"T33 {m} done")
    t = pd.DataFrame(res)
    t.to_csv(out / "tables" / "T33_frozen_threshold_operating_points.csv", index=False)
    return t


# ============================================================================== T34 calibration
def fit_logistic(y, z, offset=False, iters=50):
    """Calibration slope (y ~ a + b z) or calibration-in-the-large (y ~ a + offset z). Newton-Raphson."""
    y, z = np.asarray(y, float), np.asarray(z, float)
    X = np.ones((len(z), 1)) if offset else np.c_[np.ones(len(z)), z]
    off = z if offset else 0.0
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta + off, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def t34(a, MP, nih, iu_groups, V, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pid = nih["patient_id"].to_numpy()
    rows, bins = [], []
    for m, P in MP.items():
        temps = np.array([rev.fit_temperature(P["val"][:, k], P["yv"][:, k]) for k in range(len(NIH_LABELS))])
        ts = lambda p: sigmoid(logit(p) / temps)  # noqa: E731
        sets = [("NIH test", P["test"], P["yt"], nih14_spec(), pid[P["test_rows"]], NIH_LABELS)]
        keep, yi = iu_targets(P, a.min_pos_iu)
        sets.append(("IU", P["iu"], yi, mapped_spec(IU_FROM_NIH, keep), iu_groups if iu_groups is not None else np.arange(len(yi)), keep))
        if V is not None and m in V["models"]:
            cols = V["cols"]
            sp = mapped_spec(vd.VINDR_FROM_NIH, NAMES)
            sets.append(("VinDr", V["models"][m].mean(0), V["yM"][:, cols], [sp[j] for j in cols], np.arange(len(V["yM"])),
                         [NAMES[j] for j in cols]))
        for dset, p, y, spec, g, names in sets:
            for cal, q in (("raw", p), ("NIH-val temperature", ts(p))):
                _, s = calls_scores(q, np.full(len(NIH_LABELS), 0.5), spec)
                boots = list(patient_boot_weights(g, a.n_boot_cal, 34))
                for j, name in enumerate(names):
                    yj, sj = y[:, j], s[:, j]
                    z = logit(sj)
                    b = fit_logistic(yj, z)
                    citl = fit_logistic(yj, z, offset=True)[0]
                    bs = []
                    for w in boots:
                        idx = np.repeat(np.arange(len(yj)), w.astype(int))
                        if 0 < yj[idx].sum() < len(idx):
                            bs.append(fit_logistic(yj[idx], z[idx])[1])
                    rows.append({"model": m, "dataset": dset, "calibration": cal, "finding": name, "n": int(len(yj)), "n_pos": int(yj.sum()),
                                 "observed_prevalence": float(yj.mean()), "mean_predicted": float(sj.mean()),
                                 "calibration_in_the_large": float(citl), "calibration_slope": float(b[1]),
                                 "slope_ci95_low": float(np.percentile(bs, 2.5)) if bs else np.nan,
                                 "slope_ci95_high": float(np.percentile(bs, 97.5)) if bs else np.nan,
                                 "ece": expected_calibration_error(yj, sj)})
                    o = np.argsort(sj, kind="stable")
                    for k, part in enumerate(np.array_split(o, 10)):
                        bins.append({"model": m, "dataset": dset, "calibration": cal, "finding": name, "bin": k, "n": int(len(part)),
                                     "mean_predicted": float(sj[part].mean()), "observed": float(yj[part].mean())})
        log(f"T34 {m} done")
    t, tb = pd.DataFrame(rows), pd.DataFrame(bins)
    t.to_csv(out / "tables" / "T34_calibration_slope.csv", index=False)
    tb.to_csv(out / "tables" / "T34b_reliability_bins.csv", index=False)
    return t, tb


# ============================================================================== T35 reference strictness
def t35(a, MP, nih, V, out) -> pd.DataFrame:
    pid = nih["patient_id"].to_numpy()
    votes = V["votes"]
    cols8 = [j for j in V["cols"] if NAMES[j] != "Atelectasis"]
    vm = np.stack([votes[:, vd.VINDR_CLASSES.index(NAMES[j])] for j in range(len(NAMES))], 1)
    refs = {"any reader": ((vm >= 1).astype(int), np.ones_like(vm, float)),
            "majority (2 of 3)": ((vm >= 2).astype(int), np.ones_like(vm, float)),
            "unanimous; 1-2 votes counted negative": ((vm >= 3).astype(int), np.ones_like(vm, float)),
            "unanimous; 1-2 votes excluded": ((vm >= 3).astype(int), ((vm == 0) | (vm == 3)).astype(float))}
    rows = []
    boots = list(patient_boot_weights(np.arange(len(vm)), a.n_boot, 35))
    for m in V["models"]:
        s = vd.map_nih_scores(V["models"][m].mean(0), NIH_LABELS)
        for ref, (y, wref) in refs.items():
            vals, bvals = [], []
            fs = [WeightedAUC(y[:, j], s[:, j]) for j in cols8]
            vals = [float(f(wref[:, j])[0]) for f, j in zip(fs, cols8)]
            for w in boots:
                bvals.append(np.nanmean([float(f(wref[:, j] * w)[0]) for f, j in zip(fs, cols8)]))
            rows.append({"model": m, "dataset": "VinDr", "reference": ref, "n_findings": len(cols8),
                         "findings": "; ".join(NAMES[j] for j in cols8), "n_images_mean": float(np.mean([wref[:, j].sum() for j in cols8])),
                         "n_pos_total": int(sum(int((y[:, j] * wref[:, j]).sum()) for j in cols8)), "macro_auroc": float(np.nanmean(vals)),
                         "ci95_low": float(np.nanpercentile(bvals, 2.5)), "ci95_high": float(np.nanpercentile(bvals, 97.5)),
                         **{f"auroc_{NAMES[j]}": v for j, v in zip(cols8, vals)}})
        if m in MP:
            P = MP[m]
            yt = nih_mapped_y(P["yt"], vd.VINDR_FROM_NIH, NAMES)
            st = vd.map_nih_scores(P["test"], NIH_LABELS)
            mm, lo, hi = rev.macro_ci(yt, st, pid[P["test_rows"]], cols8, a.n_boot)
            rows.append({"model": m, "dataset": "NIH test", "reference": "NIH labels", "n_findings": len(cols8),
                         "findings": "; ".join(NAMES[j] for j in cols8), "n_images_mean": float(len(yt)),
                         "n_pos_total": int(yt[:, cols8].sum()), "macro_auroc": mm, "ci95_low": lo, "ci95_high": hi})
        log(f"T35 {m} done")
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T35_vindr_reference_common_findings.csv", index=False)
    return t


# ============================================================================== T36 readers
def fleiss_kappa_binary(marks: np.ndarray, w: np.ndarray | None = None) -> float:
    """marks: (n, 3) bool calls of three raters per image."""
    k = marks.shape[1]
    w = np.ones(len(marks)) if w is None else w
    n1 = marks.sum(1).astype(float)
    P_i = (n1 * (n1 - 1) + (k - n1) * (k - n1 - 1)) / (k * (k - 1))
    p1 = (w * n1).sum() / (w.sum() * k)
    Pbar, Pe = (w * P_i).sum() / w.sum(), p1 ** 2 + (1 - p1) ** 2
    return float((Pbar - Pe) / (1 - Pe)) if Pe < 1 else np.nan


def t36(a, V, out) -> pd.DataFrame:
    marks = V["marks"]
    M = {m: {"vd": V["models"][m].mean(0)} for m in V["models"]}
    rev.t28d_readers(a, M, marks, V["rad"], V["cols"], out)  # recomputed T28d (reader point re-estimated per resample)
    t28 = pd.read_csv(out / "tables" / "T28d_readers_vs_model.csv")
    boots = list(patient_boot_weights(np.arange(len(marks)), a.n_boot, 36))
    rows = []
    for j in V["cols"]:
        c = vd.VINDR_CLASSES.index(NAMES[j])
        mk = marks[:, :, c]
        v = mk.sum(1)
        ref = v >= 2
        kap = fleiss_kappa_binary(mk)
        kb = [fleiss_kappa_binary(mk, w) for w in boots]
        w = np.where((v == 0) | (v == 3), 3.0, 1.0)
        r = {"finding": NAMES[j], "n_images": int(len(v)), "n_majority_pos": int(ref.sum()), "n_unanimous_pos": int((v == 3).sum()),
             "n_two_of_three": int((v == 2).sum()), "n_one_of_three": int((v == 1).sum()), "fleiss_kappa": kap,
             "kappa_ci95_low": float(np.nanpercentile(kb, 2.5)), "kappa_ci95_high": float(np.nanpercentile(kb, 97.5)),
             "reader_fp_slots": int((v == 1).sum()), "reader_fn_slots": int((v == 2).sum()),
             "reader_slots_neg": int(3 * (v == 0).sum() + (v == 1).sum()), "reader_slots_pos": int(3 * (v == 3).sum() + (v == 2).sum())}
        for m in V["models"]:
            s = vd.map_nih_scores(V["models"][m].mean(0), NIH_LABELS)[:, j]
            q = t28[(t28.model == m) & (t28.finding == NAMES[j])]
            if not len(q):
                continue
            spec_r = float(q.reader_specificity.iloc[0])
            sn, wn = s[~ref], w[~ref]
            o = np.argsort(sn, kind="stable")
            cum = np.cumsum(wn[o]) / wn.sum()
            thr = sn[o][min(int(np.searchsorted(cum, spec_r)), len(sn) - 1)]
            r |= {f"{m}_threshold_at_reader_spec": float(thr), f"{m}_fp_images": int((s[~ref] > thr).sum()),
                  f"{m}_fn_images": int((s[ref] <= thr).sum()), f"{m}_tp_images": int((s[ref] > thr).sum())}
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T36_reader_agreement_counts.csv", index=False)
    return t


# ============================================================================== T37 age gap
def t37(a, V, out) -> pd.DataFrame:
    hdr = V["hdr"]
    if hdr is None or "age" not in hdr:
        return pd.DataFrame()
    age = pd.to_numeric(hdr["age"], errors="coerce").to_numpy()
    bands = {"<40": (age >= 0) & (age < 40), "40-59": (age >= 40) & (age < 60), ">=60": (age >= 60) & (age < 200)}
    aged = np.zeros(len(age), bool)
    for s in bands.values():
        aged |= s
    yM = V["yM"]
    maj14 = (V["votes"] >= 2).astype(int)
    cols_all = [j for j in range(len(NAMES)) if all(10 <= yM[s, j].sum() <= s.sum() - 10 for s in bands.values())]
    idx = np.where(aged)[0]
    rows = []

    def band_macros(m, w_img):
        s_all = vd.map_nih_scores(V["models"][m].mean(0), NIH_LABELS)
        res = {}
        for analysis in ("fixed findings", "reweighted to pooled case mix"):
            for b, sel in bands.items():
                vals = []
                for j in cols_all:
                    c14 = vd.VINDR_CLASSES.index(NAMES[j])
                    k_other = np.minimum(maj14.sum(1) - maj14[:, c14], 3)
                    ww = w_img * sel
                    if analysis == "reweighted to pooled case mix":
                        rw = np.zeros(len(ww))
                        for cls in (0, 1):
                            pool_m = (w_img * aged) * (yM[:, j] == cls)
                            here_m = ww * (yM[:, j] == cls)
                            for k in range(4):
                                pk = (pool_m * (k_other == k)).sum() / max(pool_m.sum(), 1e-9)
                                hk = (here_m * (k_other == k)).sum() / max(here_m.sum(), 1e-9)
                                rw[(yM[:, j] == cls) & (k_other == k)] = pk / hk if hk > 0 else 0.0
                        ww = ww * rw
                    vals.append(float(WeightedAUC(yM[:, j], s_all[:, j])(ww)[0]))
                res[(analysis, b)] = float(np.nanmean(vals))
        return res
    for m in V["models"]:
        base = band_macros(m, np.ones(len(age)))
        bs = []
        for wb in patient_boot_weights(idx, a.n_boot_age, 37):
            w = np.zeros(len(age))
            w[idx] = wb
            bs.append(band_macros(m, w))
        for analysis in ("fixed findings", "reweighted to pooled case mix"):
            gap = base[(analysis, "<40")] - base[(analysis, ">=60")]
            gb = [b[(analysis, "<40")] - b[(analysis, ">=60")] for b in bs]
            rows.append({"model": m, "quantity": f"AUROC gap <40 minus >=60, {analysis}", "estimate": gap,
                         "ci95_low": float(np.nanpercentile(gb, 2.5)), "ci95_high": float(np.nanpercentile(gb, 97.5)),
                         "n_images_aged": int(aged.sum()), "n_findings": len(cols_all), "findings": "; ".join(NAMES[j] for j in cols_all)})
        ch = (base[("fixed findings", "<40")] - base[("fixed findings", ">=60")]) - \
             (base[("reweighted to pooled case mix", "<40")] - base[("reweighted to pooled case mix", ">=60")])
        cb = [(b[("fixed findings", "<40")] - b[("fixed findings", ">=60")]) -
              (b[("reweighted to pooled case mix", "<40")] - b[("reweighted to pooled case mix", ">=60")]) for b in bs]
        rows.append({"model": m, "quantity": "reduction of the gap by reweighting", "estimate": ch,
                     "ci95_low": float(np.nanpercentile(cb, 2.5)), "ci95_high": float(np.nanpercentile(cb, 97.5)),
                     "n_images_aged": int(aged.sum()), "n_findings": len(cols_all), "findings": "; ".join(NAMES[j] for j in cols_all)})
        log(f"T37 {m} done")
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T37_vindr_age_gap.csv", index=False)
    return t


# ============================================================================== T38 deferral with fixed targets
def losses(p: np.ndarray, thr: np.ndarray, y_list: np.ndarray, spec) -> dict:
    """Per-case losses: share of the findings in `spec` that are wrong, and any missed critical finding."""
    calls, _ = calls_scores(p, thr, spec)
    names = [n for n, _ in spec]
    case_err = (calls != (y_list == 1)).mean(1)
    ci = [names.index(n) for n in CRITICAL if n in names]
    crit_pos = (y_list[:, ci] == 1)
    miss = (crit_pos & ~calls[:, ci]).any(1)
    return {"case error": case_err.astype(float), "critical miss": miss.astype(float), "critical_case": crit_pos.any(1)}


def certify(score, loss, lams, alpha, delta=DELTA):
    """Learn-then-Test with a fixed candidate grid: the lowest threshold (largest coverage) whose accepted-case risk is
    certified <= alpha with Hoeffding-Bentkus p-values, Bonferroni over the grid. np.inf if none."""
    best = np.inf
    for lam in lams:
        acc = score >= lam
        n = int(acc.sum())
        r = float(loss[acc].mean()) if n else 1.0
        if hb_pvalue(r, n, alpha) <= delta / len(lams) and lam < best:
            best = float(lam)
    return best


def summarise_splits(rows: list[dict], meta: dict) -> dict:
    d = pd.DataFrame(rows)
    cert = d.certified.to_numpy(bool)
    nc, nv = int(cert.sum()), int(d.violated.sum())
    out = dict(meta)
    out |= {"n_splits": int(len(d)), "n_certified": nc, "n_violated": nv,
            "violation_rate_all_splits": nv / len(d), "violation_rate_certified": (nv / nc) if nc else np.nan,
            "coverage_mean_all": float(d.coverage.mean()), "coverage_mean_certified": float(d.coverage[cert].mean()) if nc else np.nan,
            "workload_deferred_mean_certified": float(1 - d.coverage[cert].mean()) if nc else np.nan,
            "accepted_risk_mean_certified": float(d.risk[cert].mean()) if nc else np.nan,
            "critical_miss_per100_accepted_certified": float(100 * d.crit_miss_acc_rate[cert].mean()) if nc else np.nan,
            "frac_critical_cases_missed_without_review_certified": float(d.frac_crit_missed[cert].mean()) if nc else np.nan,
            "n_eval_mean": float(d.n_eval.mean()), "n_eval_critical_cases_mean": float(d.n_eval_crit.mean()),
            "n_cal_critical_cases_mean": float(d.n_cal_crit.mean())}
    return out


def evaluate_split(s_e, L_e, crit_e, miss_e, lam, alpha):
    acc = s_e >= lam
    cov = float(acc.mean())
    risk = float(L_e[acc].mean()) if acc.any() else np.nan
    return {"certified": bool(np.isfinite(lam)), "coverage": cov if np.isfinite(lam) else 0.0, "risk": risk,
            "violated": bool(np.isfinite(lam) and acc.any() and risk > alpha),
            "crit_miss_acc_rate": float(miss_e[acc].mean()) if acc.any() else np.nan,
            "frac_crit_missed": float((miss_e & acc).sum() / max(crit_e.sum(), 1)), "n_eval": int(len(s_e)), "n_eval_crit": int(crit_e.sum())}


def t38(a, MP, nih, V, out) -> pd.DataFrame:
    res = []
    for m, P in MP.items():
        thr = P["thr"]
        vpos = first_image_per_patient(nih, P["val_rows"])
        tpos = first_image_per_patient(nih, P["test_rows"])
        sc_v_all = rx.scores(P["val_seeds"], thr)
        sc_t_all = rx.scores(P["test_seeds"], thr)
        sp14 = nih14_spec()
        crit_spec = mapped_spec(CRITICAL, list(CRITICAL))
        # NIH losses: case error over 14 findings; critical miss over the four critical findings (nodule/mass merged)
        def nih_losses(p, y14):
            le = losses(p, thr, y14, sp14)
            lc = losses(p, thr, nih_mapped_y(y14, CRITICAL, list(CRITICAL)), crit_spec)
            return {"case error": le["case error"], "critical miss": lc["critical miss"], "critical_case": lc["critical_case"]}
        Lv, Lt = nih_losses(P["val"][vpos], P["yv"][vpos]), nih_losses(P["test"][tpos], P["yt"][tpos])
        uv = P["val_rows"][vpos]
        for score in SCORES:
            sv, st = sc_v_all[score][vpos], sc_t_all[score][tpos]
            lams = np.unique(np.quantile(sc_v_all[score], 1 - np.linspace(0.05, 1.0, N_GRID)))[::-1]  # fixed from NIH validation
            for loss_name in ("critical miss", "case error"):
                for alpha in TARGETS[(loss_name, "NIH")]:
                    meta = {"model": m, "score": score, "loss": loss_name, "alpha": alpha, "unit": "patient (first examination)",
                            "candidate_thresholds": f"{len(lams)} quantiles of NIH validation scores"}
                    # D1: random half of NIH validation patients -> all NIH test patients
                    rows = []
                    for rep in range(a.n_splits):
                        rng = np.random.default_rng(1000 + rep)
                        cal = rng.random(len(vpos)) < 0.5
                        lam = certify(sv[cal], Lv[loss_name][cal], lams, alpha)
                        r = evaluate_split(st, Lt[loss_name], Lt["critical_case"], Lt["critical miss"] > 0, lam, alpha)
                        r["n_cal_crit"] = int(Lv["critical_case"][cal].sum())
                        rows.append(r)
                    res.append(summarise_splits(rows, meta | {"design": "NIH validation (half of patients) -> NIH test", "n_calibration": int(len(vpos) // 2),
                                                              "full_coverage_risk_eval": float(Lt[loss_name].mean())}))
                    # D2: n labelled NIH test patients -> the other test patients
                    for n_cal in a.n_cal_nih:
                        if len(tpos) - n_cal < min(500, len(tpos) // 2):
                            continue
                        rows = []
                        for rep in range(a.n_splits):
                            rng = np.random.default_rng(7000 + rep)
                            cal = np.zeros(len(tpos), bool)
                            cal[rng.choice(len(tpos), n_cal, replace=False)] = True
                            lam = certify(st[cal], Lt[loss_name][cal], lams, alpha)
                            r = evaluate_split(st[~cal], Lt[loss_name][~cal], Lt["critical_case"][~cal], Lt["critical miss"][~cal] > 0, lam, alpha)
                            r["n_cal_crit"] = int(Lt["critical_case"][cal].sum())
                            rows.append(r)
                        res.append(summarise_splits(rows, meta | {"design": "n labelled NIH test patients -> other NIH test patients",
                                                                  "n_calibration": int(n_cal), "full_coverage_risk_eval": float(Lt[loss_name].mean())}))
            log(f"T38 {m} {score}: NIH designs done")
        if V is not None and m in V["models"]:
            pvs = V["models"][m]
            pv = pvs.mean(0)
            cols = V["cols"]
            spv = [mapped_spec(vd.VINDR_FROM_NIH, NAMES)[j] for j in cols]
            yv9 = V["yM"][:, cols]
            le = losses(pv, thr, yv9, spv)
            Lx = {"case error": le["case error"], "critical miss": le["critical miss"], "critical_case": le["critical_case"]}
            scx = rx.scores(pvs, thr)
            for score in SCORES:
                sx = scx[score]
                lams = np.unique(np.quantile(sc_v_all[score], 1 - np.linspace(0.05, 1.0, N_GRID)))[::-1]
                for loss_name in ("critical miss", "case error"):
                    for alpha in TARGETS[(loss_name, "VinDr")]:
                        meta = {"model": m, "score": score, "loss": loss_name, "alpha": alpha, "unit": "image",
                                "candidate_thresholds": f"{len(lams)} quantiles of NIH validation scores"}
                        for n_cal in a.n_cal_vindr:
                            if len(sx) - n_cal < min(500, len(sx) // 2):
                                continue
                            rows = []
                            for rep in range(a.n_splits):
                                rng = np.random.default_rng(9000 + rep)
                                cal = np.zeros(len(sx), bool)
                                cal[rng.choice(len(sx), n_cal, replace=False)] = True
                                lam = certify(sx[cal], Lx[loss_name][cal], lams, alpha)
                                r = evaluate_split(sx[~cal], Lx[loss_name][~cal], Lx["critical_case"][~cal], Lx["critical miss"][~cal] > 0, lam, alpha)
                                r["n_cal_crit"] = int(Lx["critical_case"][cal].sum())
                                rows.append(r)
                            res.append(summarise_splits(rows, meta | {"design": "n labelled VinDr images -> other VinDr images",
                                                                      "n_calibration": int(n_cal), "full_coverage_risk_eval": float(Lx[loss_name].mean())}))
                log(f"T38 {m} {score}: VinDr designs done")
        # all-negative control and full-coverage reference values
        res.append({"model": m, "design": "control: call every finding absent", "loss": "case error", "unit": "patient (first examination)",
                    "full_coverage_risk_eval": float(P["yt"][tpos].mean()), "score": "", "alpha": np.nan})
        if V is not None:
            res.append({"model": m, "design": "control: call every finding absent (VinDr)", "loss": "case error", "unit": "image",
                        "full_coverage_risk_eval": float(V["yM"][:, V["cols"]].mean()), "score": "", "alpha": np.nan})
    t = pd.DataFrame(res)
    t.to_csv(out / "tables" / "T38_deferral_fixed_targets.csv", index=False)
    return t


def t29a_counts(a, MP, nih, V, out) -> pd.DataFrame:
    """Notebook 09's T29a (NIH-validation calibration deployed on NIH test or VinDr) again, with split counts."""
    from medagent_fm.agents.conformal import calibrate_selective, evaluate_selective
    from medagent_fm.agents.evaluate import case_margin, recentre

    pid = nih["patient_id"].to_numpy()
    res = []
    for m, P in MP.items():
        if m not in V["models"]:
            continue
        thr, cols = P["thr"], V["cols"]
        px = V["models"][m].mean(0)

        def calls(p):
            return (vd.map_nih_scores(recentre(p, thr), NIH_LABELS)[:, cols] >= 0.5).astype(int)
        yv = nih_mapped_y(P["yv"], vd.VINDR_FROM_NIH, NAMES)[:, cols]
        yt = nih_mapped_y(P["yt"], vd.VINDR_FROM_NIH, NAMES)[:, cols]
        lv, lt, lx = (calls(P["val"]) != yv).mean(1), (calls(P["test"]) != yt).mean(1), (calls(px) != V["yM"][:, cols]).mean(1)
        sv, s_t, sx = case_margin(P["val"], thr), case_margin(P["test"], thr), case_margin(px, thr)
        vpid = pid[P["val_rows"]]
        uv = np.unique(vpid)
        for dname, (sd, ld) in {"NIH test": (s_t, lt), "VinDr": (sx, lx)}.items():
            r_full = float(ld.mean())
            for off in (0.01, 0.02, 0.05):
                al = r_full - off
                n_c = n_v = 0
                cov = []
                for rep in range(a.n_splits):
                    rng = np.random.default_rng(1000 + rep)
                    cal = np.isin(vpid, rng.choice(uv, len(uv) // 2, replace=False))
                    c = calibrate_selective(sv[cal], lv[cal], al, delta=DELTA)
                    e = evaluate_selective(sd, ld, c["lambda"])
                    cert = bool(np.isfinite(c["lambda"]))
                    n_c += cert
                    n_v += bool(e["coverage"] > 0 and e["risk_accepted"] > al)
                    cov.append(e["coverage"])
                res.append({"model": m, "deployed_on": dname, "target_offset": off, "alpha": al, "nih_val_risk_full": float(lv.mean()),
                            "deployed_risk_full": r_full, "n_splits": a.n_splits, "n_certified": n_c, "n_violated": n_v,
                            "violation_rate_all_splits": n_v / a.n_splits, "violation_rate_certified": n_v / n_c if n_c else np.nan,
                            "coverage_mean": float(np.mean(cov))})
    t = pd.DataFrame(res)
    t.to_csv(out / "tables" / "T29a_counts.csv", index=False)
    return t


# ============================================================================== T39 saliency statistics
def holm(pv: dict) -> dict:
    keys = sorted(pv, key=lambda k: pv[k])
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pv[k]))
        out[k] = run
    return out


def paired_boot(d: np.ndarray, groups: np.ndarray, n_boot: int, seed: int):
    _, inv = np.unique(groups, return_inverse=True)
    k = inv.max() + 1
    s, c = np.bincount(inv, weights=d, minlength=k), np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        b.append((w * s).sum() / max((w * c).sum(), 1))
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), np.array(b)


def nih_position_baseline(boxes: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-out mean centre of the other boxes of the same finding (NIH boxes are on 1024 x 1024 images)."""
    b = boxes.copy()
    b["cx"], b["cy"] = (b.x + b.w / 2) / 1024.0, (b.y + b.h / 2) / 1024.0
    out = []
    for lab, g in b.groupby("label"):
        sx, sy, n = g.cx.sum(), g.cy.sum(), len(g)
        for r in g.itertuples():
            if n < 2:
                continue
            px, py = (sx - r.cx) / (n - 1) * 1024, (sy - r.cy) / (n - 1) * 1024
            out.append({"box_id": r.box_id, "image_id": r.image_id, "label": lab,
                        "hit": bool(r.x <= px <= r.x + r.w and r.y <= py <= r.y + r.h)})
    return pd.DataFrame(out)


def t39(a, nih, V, out) -> pd.DataFrame:
    rows = []
    pid_of = dict(zip(nih["image_id"], nih["patient_id"]))
    xdir = Path(a.finalized) / "xai_methods"
    pg = {}
    for f in sorted(xdir.glob("pointing_*.csv")):
        model, meth = f.stem[len("pointing_"):].rsplit("_", 1)
        pg[(model, meth)] = pd.read_csv(f)
    pv = {}
    for (model, meth), d in pg.items():
        if meth == "gradcam" or (model, "gradcam") not in pg:
            continue
        mrg = d.merge(pg[(model, "gradcam")][["box_id", "hit"]], on="box_id", suffixes=("", "_gc"))
        diff = mrg.hit.astype(float).to_numpy() - mrg.hit_gc.astype(float).to_numpy()
        lo, hi, _ = paired_boot(diff, mrg.image_id.map(pid_of).to_numpy(), a.n_boot, 39)
        p = mcnemar_exact(mrg.hit.to_numpy(), mrg.hit_gc.to_numpy())
        pv[f"NIH|{model}|{meth}"] = p
        rows.append({"part": "pointing, paired vs Grad-CAM", "dataset": "NIH", "model": model, "method": meth, "n": int(len(mrg)),
                     "hit_rate": float(mrg.hit.mean()), "hit_rate_gradcam": float(mrg.hit_gc.mean()), "difference": float(diff.mean()),
                     "ci95_low": lo, "ci95_high": hi, "cluster": "patient", "mcnemar_p": p,
                     "n_method_only": int((mrg.hit & ~mrg.hit_gc).sum()), "n_gradcam_only": int((~mrg.hit & mrg.hit_gc).sum())})
    # occlusion wins / ties / losses
    from scipy.stats import binomtest
    for f in sorted(xdir.glob("occlusion_*.csv")):
        model, meth = f.stem[len("occlusion_"):].rsplit("_", 1)
        if f.stat().st_size < 3:
            continue
        o = pd.read_csv(f)
        dd = o.drop_salient.to_numpy() - o.drop_moved_mask.to_numpy()
        for tol in (0.0, TIE_TOL):
            w, l = int((dd > tol).sum()), int((dd < -tol).sum())
            tie = int(len(dd) - w - l)
            rows.append({"part": "occlusion", "dataset": "NIH", "model": model, "method": meth, "n": int(len(dd)), "tie_tolerance": tol,
                         "wins": w, "ties": tie, "losses": l, "win_share_ties_as_failures": w / len(dd),
                         "sign_test_p": float(binomtest(w, w + l, 0.5).pvalue) if w + l else 1.0,
                         "mean_drop_salient": float(o.drop_salient.mean()), "mean_drop_moved": float(o.drop_moved_mask.mean()),
                         "mean_difference": float(dd.mean())})
    # position baseline on NIH boxes
    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    if bbox_f is not None:
        boxes = load_test_boxes(str(bbox_f), nih, NIH_LABELS)
        pb = nih_position_baseline(boxes)
        lo, hi, _ = paired_boot(pb.hit.astype(float).to_numpy(), pb.image_id.map(pid_of).to_numpy(), a.n_boot, 391)
        rows.append({"part": "position baseline", "dataset": "NIH", "model": "none", "method": "mean location of the other boxes",
                     "n": int(len(pb)), "hit_rate": float(pb.hit.mean()), "ci95_low": lo, "ci95_high": hi, "cluster": "patient",
                     "n_images": int(boxes.image_id.nunique())})
        for lab, g in pb.groupby("label"):
            rows.append({"part": "position baseline, per finding", "dataset": "NIH", "model": "none", "method": lab, "n": int(len(g)),
                         "hit_rate": float(g.hit.mean())})
    # VinDr: recomputed pointing with argmax locations
    vx = None
    if V is not None and (rev.cdir(a) / "xai11").exists():
        files = sorted((rev.cdir(a) / "xai11").glob("pointing_*.csv"))
        if files:
            vx = {tuple(f.stem[len("pointing_"):].rsplit("_", 1)): pd.read_csv(f) for f in files}
            for rule in ("hit_any", "hit_single"):
                for (model, meth), d in vx.items():
                    lo, hi, _ = paired_boot(d[rule].astype(float).to_numpy(), d.row.to_numpy(), a.n_boot, 392)
                    rows.append({"part": f"pointing, {'any marking reader' if rule == 'hit_any' else 'single reader'} box", "dataset": "VinDr",
                                 "model": model, "method": meth, "n": int(len(d)), "hit_rate": float(d[rule].mean()), "ci95_low": lo, "ci95_high": hi,
                                 "cluster": "image"})
                    if meth == "gradcam" or (model, "gradcam") not in vx:
                        continue
                    g = vx[(model, "gradcam")]
                    mrg = d.merge(g[["row", "finding", rule]], on=["row", "finding"], suffixes=("", "_gc"))
                    diff = mrg[rule].astype(float).to_numpy() - mrg[f"{rule}_gc"].astype(float).to_numpy()
                    lo, hi, _ = paired_boot(diff, mrg.row.to_numpy(), a.n_boot, 393)
                    p = mcnemar_exact(mrg[rule].to_numpy(), mrg[f"{rule}_gc"].to_numpy())
                    if rule == "hit_any":
                        pv[f"VinDr|{model}|{meth}"] = p
                    rows.append({"part": f"pointing, paired vs Grad-CAM ({'any reader' if rule == 'hit_any' else 'single reader'})",
                                 "dataset": "VinDr", "model": model, "method": meth, "n": int(len(mrg)), "hit_rate": float(mrg[rule].mean()),
                                 "hit_rate_gradcam": float(mrg[f"{rule}_gc"].mean()), "difference": float(diff.mean()), "ci95_low": lo,
                                 "ci95_high": hi, "cluster": "image", "mcnemar_p": p})
            # position baseline on VinDr (leave-one-image-out mean centre of the finding's boxes)
            pb = vindr_position_baseline(a, V)
            if len(pb):
                for rule in ("hit_any", "hit_single"):
                    lo, hi, _ = paired_boot(pb[rule].astype(float).to_numpy(), pb.row.to_numpy(), a.n_boot, 394)
                    rows.append({"part": f"position baseline ({'any reader' if rule == 'hit_any' else 'single reader'})", "dataset": "VinDr",
                                 "model": "none", "method": "mean location of the other images' boxes", "n": int(len(pb)),
                                 "hit_rate": float(pb[rule].mean()), "ci95_low": lo, "ci95_high": hi, "cluster": "image"})
    # Holm within each dataset family
    for fam in ("NIH", "VinDr"):
        sub = {k: v for k, v in pv.items() if k.startswith(fam + "|")}
        if sub:
            h = holm(sub)
            for r in rows:
                key = f"{r['dataset']}|{r['model']}|{r['method']}"
                if r["dataset"] == fam and r["part"].startswith("pointing, paired") and "single" not in r["part"] and key in h:
                    r["holm_p"] = h[key]
                    r["family_size"] = len(sub)
    # cross-dataset difference in (IG - Grad-CAM) on the six findings boxed in both datasets, single-reader rule on VinDr
    if vx is not None:
        nmap = {"convnext_tiny": "stageA_convnext_tiny", "densenet121": "stageA_densenet121", "vit_base": "stageA_vit_base",
                "dinov2_vitb14": "stageA_dinov2_vitb14", f"{ENC}-tuned{tuned_size(a)}": f"tuned{tuned_size(a)}"}
        rng = np.random.default_rng(395)
        for nm_, vm_ in nmap.items():
            if not all(k in pg for k in ((nm_, "ig"), (nm_, "gradcam"))) or not all(k in vx for k in ((vm_, "ig"), (vm_, "gradcam"))):
                continue
            n_ = pg[(nm_, "ig")].merge(pg[(nm_, "gradcam")][["box_id", "hit"]], on="box_id", suffixes=("", "_gc"))
            n_ = n_[n_.label.isin(COMMON_BOXED)]
            dn = n_.hit.astype(float).to_numpy() - n_.hit_gc.astype(float).to_numpy()
            gn = n_.image_id.map(pid_of).to_numpy()
            v_ = vx[(vm_, "ig")].merge(vx[(vm_, "gradcam")][["row", "finding", "hit_single"]], on=["row", "finding"], suffixes=("", "_gc"))
            v_ = v_[v_.finding.isin(set(COMMON_BOXED.values()))]
            dv = v_.hit_single.astype(float).to_numpy() - v_.hit_single_gc.astype(float).to_numpy()
            gv = v_.row.to_numpy()
            _, _, bn = paired_boot(dn, gn, a.n_boot, int(rng.integers(1e6)))
            _, _, bvv = paired_boot(dv, gv, a.n_boot, int(rng.integers(1e6)))
            did = bvv - bn
            rows.append({"part": "cross-dataset (IG - Grad-CAM), common findings", "dataset": "VinDr minus NIH", "model": vm_, "method": "ig",
                         "n": int(len(dn) + len(dv)), "difference_nih": float(dn.mean()), "difference_vindr": float(dv.mean()),
                         "difference": float(dv.mean() - dn.mean()), "ci95_low": float(np.percentile(did, 2.5)),
                         "ci95_high": float(np.percentile(did, 97.5)), "cluster": "patient (NIH), image (VinDr)"})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T39_saliency_statistics.csv", index=False)
    return t


def vindr_pairs(a, lab) -> list[dict]:
    """rev.xai_pairs with the same sampling (seed 0, at most N per finding), keeping each box's reader."""
    rng = np.random.default_rng(0)
    out = []
    bx = lab["boxes"]
    for name in NAMES:
        c = vd.VINDR_CLASSES.index(name)
        cand = np.where(lab["ok"] & (lab["votes"][:, c] >= 2))[0]
        b = bx[(bx.vindr_class == name) & bx.row.isin(cand)]
        cand = np.array(sorted(b.row.unique()))
        if len(cand) > a.xai_per_label:
            cand = np.sort(rng.choice(cand, a.xai_per_label, replace=False))
        for r, g in b[b.row.isin(cand)].groupby("row"):
            out.append({"row": int(r), "finding": name, "boxes": g[["x", "y", "w", "h"]].to_numpy(float),
                        "rad": g["rad_id"].astype(str).to_numpy()})
    return out


def _in_boxes(px, py, boxes, g, sel=None):
    hit = False
    for k, b in enumerate(boxes):
        if sel is not None and not sel[k]:
            continue
        x0, y0, w, h = box_to_input_frame(*b, g)
        hit |= bool((x0 <= px <= x0 + w) and (y0 <= py <= y0 + h))
    return hit


def vindr_position_baseline(a, V) -> pd.DataFrame:
    lab = V["lab"]
    pairs = vindr_pairs(a, lab)
    _, geo, _ = open_cache(rev.vprefix(a, a.img_size))
    size = a.img_size
    rec = []
    for pr in pairs:
        g = geo[pr["row"]]
        _, _, scale, padx, pady = g
        cw, ch = size - 2 * padx, size - 2 * pady
        cs = [((b[0] + b[2] / 2) * scale / cw, (b[1] + b[3] / 2) * scale / ch) for b in pr["boxes"]]
        rec.append((pr, np.mean([c[0] for c in cs]), np.mean([c[1] for c in cs])))
    out = []
    by = {}
    for pr, cx, cy in rec:
        by.setdefault(pr["finding"], []).append((pr, cx, cy))
    for fnd, lst in by.items():
        sx, sy, n = sum(x[1] for x in lst), sum(x[2] for x in lst), len(lst)
        for pr, cx, cy in lst:
            if n < 2:
                continue
            g = geo[pr["row"]]
            _, _, scale, padx, pady = g
            px, py = padx + (sx - cx) / (n - 1) * (size - 2 * padx), pady + (sy - cy) / (n - 1) * (size - 2 * pady)
            single = pr["rad"] == min(pr["rad"])
            out.append({"row": pr["row"], "finding": fnd, "hit_any": _in_boxes(px, py, pr["boxes"], g),
                        "hit_single": _in_boxes(px, py, pr["boxes"], g, single)})
    return pd.DataFrame(out)


# ============================================================================== GPU jobs
def job_vindr_inf(a, device):
    for g, (dirs, size) in model_dirs(a).items():
        rev.wait_vindr(a, size)
        mm, _, _ = open_cache(rev.vprefix(a, size))
        for d in dirs:
            f = rev.pred_dir(a) / f"{g}_{d.name}.npy"
            if f.exists() or not (d / "best_state.pt").exists():
                continue
            t = time.time()
            model = fin.load_clf(d / "best_state.pt", ENC, size, device)
            np.save(f, rev.predict_cache(model, mm, a.batch, device).astype(np.float32))
            log(f"vindr: {g} {d.name} ({(time.time() - t) / 60:.1f} min)")
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None


def job_xai_vindr(a, device):
    st = tuned_size(a)
    rev.wait_vindr(a, a.img_size)
    lab = rev.load_labels(a)
    pairs = vindr_pairs(a, lab)
    specs = [(f"stageA_{e}", Path(a.src) / "runs" / f"{e}_s{a.xai_seed}", e, a.img_size) for e in a.xai_encoders]
    specs.append((f"tuned{st}", Path(a.tuned) / "runs_tuned" / f"{ENC}_s{a.xai_seed}", ENC, st))
    xdir = rev.cdir(a) / "xai11"
    xdir.mkdir(exist_ok=True)
    log(f"xai: {len(pairs)} VinDr (image, finding) pairs")
    for name, rd, enc, size in specs:
        if not (rd / "best_state.pt").exists():
            continue
        rev.wait_vindr(a, size)
        mm, geo, _ = open_cache(rev.vprefix(a, size))
        model = fin.load_clf(rd / "best_state.pt", enc, size, device)
        layer = cam_target_layer(model)
        for meth in ["gradcam", "ig"] + (["rollout"] if enc in VIT else []):
            f = xdir / f"pointing_{name}_{meth}.csv"
            if f.exists():
                continue
            t = time.time()
            m = make_method(meth, model, enc, layer)
            rows = []
            try:
                for pr in pairs:
                    r, g = pr["row"], geo[pr["row"]]
                    x = gpu_prep(torch.from_numpy(np.array(mm[r]))[None, None].to(device))
                    srcs = [NIH_LABELS.index(s) for s in vd.VINDR_FROM_NIH[pr["finding"]]]
                    j = srcs[0]
                    if len(srcs) > 1:
                        with torch.no_grad():
                            j = srcs[int(model(x)[0, srcs].float().argmax())]
                    cam = m(x, j)[0]
                    py, px = np.unravel_index(np.argmax(cam), cam.shape)
                    single = pr["rad"] == min(pr["rad"])
                    rows.append({"row": r, "finding": pr["finding"], "nih_output": NIH_LABELS[j], "px": int(px), "py": int(py),
                                 "hit_any": _in_boxes(px, py, pr["boxes"], g), "hit_single": _in_boxes(px, py, pr["boxes"], g, single),
                                 "n_readers_boxed": int(len(set(pr["rad"])))})
            finally:
                m.remove()
            d = pd.DataFrame(rows)
            d.to_csv(f, index=False)
            log(f"xai: {name} {meth}: hit {d.hit_any.mean():.3f} (single reader {d.hit_single.mean():.3f}) ({(time.time() - t) / 60:.1f} min)")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None


def job_examples(a, device, nih: pd.DataFrame):
    """Four NIH test radiographs (one boxed finding each, drawn at random with a fixed seed) through the pipeline."""
    from PIL import Image

    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    if bbox_f is None:
        raise RuntimeError("BBox_List_2017.csv not found")
    boxes = load_test_boxes(str(bbox_f), nih, NIH_LABELS)
    st = tuned_size(a)
    g = f"tuned{st}"
    dirs, size = model_dirs(a)[g]
    P = load_preds(dirs)
    sc_v = rx.scores(P["val_seeds"], P["thr"])
    cut = {s: float(np.quantile(sc_v[s], 0.2)) for s in SCORES}
    pos_of = {int(r): i for i, r in enumerate(P["test_rows"])}
    rng = np.random.default_rng(EXAMPLE_SEED)
    rd = Path(a.tuned) / "runs_tuned" / f"{ENC}_s{a.xai_seed}"
    model = fin.load_clf(rd / "best_state.pt", ENC, size, device)
    layer = cam_target_layer(model)
    meths = {k: make_method(k, model, ENC, layer) for k in ("gradcam", "ig")}
    ex = {}
    try:
        for k, lab_ in enumerate(EXAMPLE_FINDINGS):
            cand = boxes[(boxes.label == lab_) & boxes.row.isin(list(pos_of))]
            if not len(cand):
                continue
            b = cand.iloc[int(rng.integers(len(cand)))]
            path = nih.loc[int(b.row), "image_path"]
            raw = Image.open(path).convert("L")
            W0, H0 = raw.size
            raw512 = np.asarray(raw.resize((512, int(round(512 * H0 / W0))), Image.BILINEAR), np.uint8)
            img, geo = dp.load_and_normalize(path, size=size, return_geometry=True)
            x = gpu_prep(torch.from_numpy((img * 255).round().astype(np.uint8))[None, None].to(device))
            j = NIH_LABELS.index(lab_)
            maps = {m_: meths[m_](x, j)[0].astype(np.float16) for m_ in meths}
            i = pos_of[int(b.row)]
            ps = P["test_seeds"][:, i:i + 1]
            scs = rx.scores(ps, P["thr"])
            ex[f"ex{k}"] = {"finding": lab_, "image_id": b.image_id, "raw512": raw512, "raw_size": np.array([W0, H0]),
                            "box_raw": np.array([b.x, b.y, b.w, b.h], float), "input": (img * 255).round().astype(np.uint8),
                            "box_input": np.array(box_to_input_frame(b.x, b.y, b.w, b.h, geo), float),
                            "gradcam": maps["gradcam"], "ig": maps["ig"], "prob": P["test"][i], "prob_seeds": P["test_seeds"][:, i],
                            "thr": P["thr"], "y": P["yt"][i], "labels": np.array(NIH_LABELS),
                            "score_entropy": float(scs["mean binary entropy"][0]), "cut_entropy": cut["mean binary entropy"],
                            "score_margin": float(scs["min threshold margin (ours)"][0]), "cut_margin": cut["min threshold margin (ours)"],
                            "deferred_entropy": bool(scs["mean binary entropy"][0] < cut["mean binary entropy"])}
            log(f"examples: {lab_} {b.image_id} p={P['test'][i, j]:.3f} thr={P['thr'][j]:.3f}")
    finally:
        for m_ in meths.values():
            m_.remove()
    (Path(a.out) / "examples").mkdir(exist_ok=True)
    flat = {f"{k}__{f}": v for k, d in ex.items() for f, v in d.items()}
    np.savez_compressed(Path(a.out) / "examples" / "examples_nih.npz", **flat)
    (Path(a.out) / "examples" / "selection.json").write_text(json.dumps(
        {"rule": f"one NIH test box per finding, drawn with numpy default_rng({EXAMPLE_SEED}) among boxes of that finding",
         "model": f"{g}, seed {a.xai_seed} for saliency; three-seed ensemble for probabilities and deferral",
         "examples": {k: {"finding": d["finding"], "image_id": d["image_id"]} for k, d in ex.items()}}, indent=1))


def run_worker(a, device, order):
    out = Path(a.out)
    nih = None
    for job in order:
        if not roe.claim(out, f"x11_{job}"):
            continue
        log(f"job {job} started")
        try:
            if job == "vindr_inf":
                job_vindr_inf(a, device)
            elif job == "xai_vindr":
                job_xai_vindr(a, device)
            elif job == "examples":
                nih = nih if nih is not None else read_nih(a, out)
                job_examples(a, device, nih)
        except Exception as e:
            log(f"job {job} FAILED {e!r}")
            traceback.print_exc()
            (out / "errors").mkdir(exist_ok=True)
            (out / "errors" / f"{job}.txt").write_text(traceback.format_exc())


def spawn(argv, n_gpu: int, jobs):
    base = list(argv) if argv is not None else sys.argv[1:]
    procs = []
    for k in range(max(1, n_gpu)):
        env = dict(os.environ)
        if n_gpu > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(k)
        procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *base, "--phase", "worker",
                                       "--worker-id", str(k), "--t0", repr(T0), "--job-order", ",".join(jobs)], env=env))
    return procs


def read_nih(a, out: Path) -> pd.DataFrame:
    nih = roe.read_table(next((out / "manifests").glob("nih_manifest.*")))
    return nih[nih["image_path"].notna()].reset_index(drop=True)


def iu_groups_for(a, out: Path, n: int):
    f = next((out / "manifests").glob("iu_manifest.*"), None)
    if f is None:
        return None
    iu = roe.read_table(f)
    iu = iu[iu["view"] == "FRONTAL"].reset_index(drop=True)
    if len(iu) != n:
        log(f"IU manifest has {len(iu)} frontal rows, predictions {n}: image-level bootstrap")
        return None
    return iu["patient_id"].to_numpy()


# ============================================================================== main
def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--finalized", required=True)
    ap.add_argument("--vindr-root", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--xai-seed", type=int, default=13)
    ap.add_argument("--xai-per-label", type=int, default=150)
    ap.add_argument("--xai-encoders", nargs="*", default=XAI_SPECS)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-cal", type=int, default=200)
    ap.add_argument("--n-boot-age", type=int, default=500)
    ap.add_argument("--n-boot-readers", type=int, default=500)
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--n-cal-nih", nargs="+", type=int, default=[50, 100, 200, 400, 800, 1600])
    ap.add_argument("--n-cal-vindr", nargs="+", type=int, default=[100, 200, 400, 800, 1600, 3200])
    ap.add_argument("--min-pos-iu", type=int, default=20)
    ap.add_argument("--min-pos", type=int, default=20)
    ap.add_argument("--min-reader-pos", type=int, default=10)
    ap.add_argument("--wait-hours", type=float, default=6.0)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-vindr", type=int, default=None, help="smoke tests only")
    ap.add_argument("--analysis-only", action="store_true", help="tables from the scratch cache")
    ap.add_argument("--skip-vindr", action="store_true", help="NIH and IU analyses only")
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--job-order", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.t0:
        T0 = a.t0
    fin.T0 = rx.T0 = rev.T0 = roe.T0 = T0
    if a.worker_id is not None:
        WORKER = f"[gpu {a.worker_id}]"
    out = Path(a.out)
    for d in ("tables", "figures", "manifests"):
        (out / d).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.phase == "worker":
        run_worker(a, device, a.job_order.split(","))
        return
    for f in (Path(a.src) / "manifests").glob("*_manifest.*"):
        if not (out / "manifests" / f.name).exists():
            shutil.copy2(f, out / "manifests" / f.name)
        relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    nih = read_nih(a, out)
    summary = {"errors": {}, "pre_specified": {"targets": {f"{k[0]} | {k[1]}": v for k, v in TARGETS.items()},
                                               "critical_findings": list(CRITICAL), "delta": DELTA, "candidate_grid": N_GRID,
                                               "example_seed": EXAMPLE_SEED, "tie_tolerance": TIE_TOL}}
    procs, jobs = [], []
    if not a.skip_vindr and not a.analysis_only:
        root = Path(a.vindr_root) if a.vindr_root else vd.find_vindr()
        if root is None:
            raise SystemExit("VinBigData competition data not found")
        ids = sorted(pd.read_csv(root / "train.csv", usecols=["image_id"])["image_id"].unique().tolist())
        if a.max_vindr:
            ids = ids[:a.max_vindr]
        _, votes, n_readers, boxes = vd.read_annotations(root / "train.csv", ids)
        rad, marks, ok3 = vd.reader_marks(root / "train.csv", ids)
        np.savez(rev.cdir(a) / "labels.npz", votes=votes, n_readers=n_readers, ok3=ok3, marks=marks, rad=rad.astype(str), image_ids=np.array(ids))
        boxes.to_csv(rev.cdir(a) / "boxes.csv", index=False)
        jobs = ["vindr_inf", "examples", "xai_vindr"]
        n_gpu = torch.cuda.device_count()
        procs = spawn(argv, n_gpu, jobs) if n_gpu > 0 else []
        sizes = sorted({a.img_size, tuned_size(a)})
        if not all(rev.vindr_ready(a, s) for s in sizes):
            t = time.time()
            hdr = vd.build_dicom_cache([str(root / "train" / f"{i}.dicom") for i in ids], {s: rev.vprefix(a, s) for s in sizes},
                                       workers=a.cache_workers, log=log)
            hdr.to_csv(rev.cdir(a) / "headers.csv", index=False)
            summary["dicom_failed"] = int(hdr["error"].notna().sum()) if "error" in hdr else 0
            log(f"VinDr caches done in {(time.time() - t) / 60:.1f} min")
    elif a.skip_vindr and not a.analysis_only:
        jobs = ["examples"]
        n_gpu = torch.cuda.device_count()
        procs = spawn(argv, n_gpu, jobs) if n_gpu > 0 else []
    # CPU analyses on NIH and IU while the GPUs work
    MP = {m: load_preds(dirs) for m, (dirs, _) in model_dirs(a).items() if dirs}
    n_iu = len(next(iter(MP.values()))["yi"])
    iu_groups = iu_groups_for(a, out, n_iu)
    summary["iu_grouping"] = "patient (uid)" if iu_groups is not None else "image"
    if not procs and jobs and not a.analysis_only:
        run_worker(a, device, jobs)
    summary["worker_exit_codes"] = [p.wait() for p in procs]
    V = None
    if not a.skip_vindr:
        lab = rev.load_labels(a)
        ok = lab["ok"]
        votes = lab["votes"][ok]
        yM, _ = vd.mapped_targets(votes, "majority")
        hf = rev.cdir(a) / "headers.csv"
        V = {"lab": lab, "ok": ok, "votes": votes, "marks": lab["marks"][ok], "rad": lab["rad"][ok], "yM": yM,
             "cols": rev.valid_cols(yM, a.min_pos), "hdr": pd.read_csv(hf)[ok].reset_index(drop=True) if hf.exists() else None,
             "models": {}}
        for g in model_dirs(a):
            p = vindr_seed_probs(a, g, ok)
            if p is not None:
                V["models"][g] = p
        summary["vindr_images"] = int(ok.sum())
        summary["vindr_findings"] = [NAMES[j] for j in V["cols"]]
    steps = [("T33", lambda: t33(a, MP, nih, iu_groups, V, out)), ("T34", lambda: t34(a, MP, nih, iu_groups, V, out)[0]),
             ("T38", lambda: t38(a, MP, nih, V, out)), ("T39", lambda: t39(a, nih, V, out))]
    if V is not None and V["models"]:
        steps += [("T35", lambda: t35(a, MP, nih, V, out)), ("T36", lambda: t36(a, V, out)), ("T37", lambda: t37(a, V, out)),
                  ("T29a_counts", lambda: t29a_counts(a, MP, nih, V, out))]
    for name, fn in steps:
        try:
            t = time.time()
            r = fn()
            summary[name] = f"{len(r)} rows" if r is not None else "none"
            log(f"{name} done ({(time.time() - t) / 60:.1f} min)")
        except Exception as e:
            traceback.print_exc()
            summary["errors"][name] = repr(e)
    if (out / "errors").exists():
        summary["job_errors"] = {f.stem: f.read_text()[-800:] for f in (out / "errors").glob("*.txt")}
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_revision.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
