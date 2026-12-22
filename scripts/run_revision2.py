#!/usr/bin/env python
"""Notebook 12: analyses for the 20-phase audit (NIH ChestX-ray14 only; GPU T4 x2; internet only if Qwen must be rerun).

    python scripts/run_revision2.py --src <nb01>/results --tuned <nb04>/results --finalized <nb05>/results \
        --out /kaggle/working/results [--fm-root <output of the notebook that ran the Qwen evidence test>]

No VinDr data are read. Every threshold and deferral cut-off comes from NIH validation; nothing is tuned on a test set.

T40  Saliency across training seeds: pointing-game hits of Grad-CAM and Integrated Gradients for both ConvNeXt-T models
     (Stage A at 224 px, tuned at 320 px; seeds 13, 42 and 2026) on the 984 NIH test boxes. Per seed: hit rate with a
     patient-cluster bootstrap CI; across seeds: SD and range, Fleiss kappa of hit/miss, share of boxes on which all seeds
     agree, mean distance between the saliency maxima of two seeds, and (IG - Grad-CAM) per seed. T40b: per finding.
T41  Per-finding pointing hit rates for every model and method of notebook 05 (seed 13), for rank tests over findings.
T42  Deletion and insertion curves (Petsiuk et al. 2018) for Grad-CAM, IG and a smoothed random map on 400 NIH test images
     per model (top finding above 0.5, as in the occlusion test): pixels removed in saliency order and replaced by the image
     mean (deletion), or restored in saliency order into a blurred copy (insertion), 21 steps; area under each curve,
     with patient-cluster bootstrap CIs and paired differences.
T43  Evidence test, paired: change in P(finding) when the expert box is masked, Qwen2.5-VL-3B against the Stage A
     ConvNeXt-T (mean of three seeds) on the same boxes; patient-cluster bootstrap CI of the difference and Wilcoxon test.
T44  White-box PGD against the deployed three-seed tuned ensemble (L-inf eps 0.5, 1 and 2/255 on the [0, 1] input scale,
     10 steps of eps/4, random start, binary cross-entropy of the ensemble mean against the NIH labels) on 2,000 random
     NIH test images: macro AUROC, mean sensitivity and specificity at the frozen thresholds, and the share deferred by
     the entropy rule at its validation cut-off. Perturbations are applied to the floating-point input (no 8-bit rounding).
T45  NIH test subgroups (sex, age band, view position) for both ensembles: macro AUROC over a fixed finding set per
     variable, mean sensitivity and false-positive rate at the frozen thresholds, gaps between levels with
     patient-cluster bootstrap CIs.

Per-box and per-image files stay in the run's raw/ folder; only aggregate tables are meant to leave Kaggle.
Research code; not for clinical use.
"""
from __future__ import annotations

import argparse
import glob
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_extras as rx  # noqa: E402
import run_finalize as fin  # noqa: E402
import run_open_experiments as roe  # noqa: E402
import run_revision as rv  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.cache import box_to_input_frame  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import NIH_LABELS, sigmoid  # noqa: E402
from medagent_fm.eval.metrics import WeightedAUC, patient_boot_weights  # noqa: E402
from medagent_fm.models.classifier import cam_target_layer  # noqa: E402
from medagent_fm.xai.benchmark import load_test_boxes  # noqa: E402
from medagent_fm.xai.methods import box_evidence_test, make_method  # noqa: E402

T0 = time.time()
WORKER = ""
ENC = "convnext_tiny"
DEL_ENCODERS = ["convnext_tiny", "densenet121", "vit_base"]  # Stage A models at 224 px, plus the tuned ConvNeXt-T
NIH_XAI = {"convnext_tiny": "convnext_tiny", "densenet121": "densenet121", "vit_base": "vit_base", "dinov2_vitb14": "dinov2_vitb14"}
SAMPLE_SEED = 2026
AGE_BANDS = [(-1, 40, "<40"), (40, 60, "40-59"), (60, 200, ">=60")]
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def log(*m):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER} ", *m, flush=True)


def norm(x01: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) in [0,1] -> ImageNet-normalised (B,3,H,W), as gpu_prep does for uint8 input."""
    x = x01.expand(-1, 3, -1, -1)
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


def image_cache(nih: pd.DataFrame, rows: np.ndarray, size: int):
    """uint8 images (n, size, size) and geometries for the unique manifest rows; returns (mm, geo, row -> position)."""
    uniq = np.unique(np.asarray(rows, int))
    mm = np.zeros((len(uniq), size, size), np.uint8)
    geo = np.zeros((len(uniq), 5), np.float32)
    for i, r in enumerate(uniq):
        img, g = dp.load_and_normalize(nih["image_path"].iloc[r], size=size, return_geometry=True)
        mm[i] = (img * 255).round().astype(np.uint8)
        geo[i] = g
    return mm, geo, {int(r): i for i, r in enumerate(uniq)}


def x01_of(mm, pos, rows, device) -> torch.Tensor:
    return torch.from_numpy(np.stack([mm[pos[int(r)]] for r in rows])).float().div(255.0)[:, None].to(device)


def read_nih(a, out: Path) -> pd.DataFrame:
    return rv.read_nih(a, out)


def nih_boxes(a, nih: pd.DataFrame) -> pd.DataFrame:
    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    if bbox_f is None:
        raise RuntimeError("BBox_List_2017.csv not found")
    b = load_test_boxes(str(bbox_f), nih, NIH_LABELS)
    return b.head(a.max_boxes) if a.max_boxes else b


def cluster_ci(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int = 0):
    lo, hi, _ = rv.paired_boot(np.asarray(values, float), np.asarray(groups), n_boot, seed)
    return float(np.mean(values)), lo, hi


# ============================================================================== GPU job: saliency across seeds (T40 raw)
def pointing(method, bx: pd.DataFrame, mm, geo, device) -> pd.DataFrame:
    out = []
    for r in bx.itertuples(index=False):
        x0, y0, w, h = box_to_input_frame(r.x, r.y, r.w, r.h, geo[r.row])
        x = norm(torch.from_numpy(mm[r.row]).float().div(255.0)[None, None].to(device))
        c = method(x, NIH_LABELS.index(r.label))[0]
        py, px = np.unravel_index(np.argmax(c), c.shape)
        out.append({"box_id": int(r.box_id), "image_id": r.image_id, "label": r.label, "px": int(px), "py": int(py),
                    "hit": bool((x0 <= px <= x0 + w) and (y0 <= py <= y0 + h))})
    return pd.DataFrame(out)


def job_seeds(a, device, nih, boxes, raw: Path):
    st = rv.tuned_size(a)
    for name, base, size in (("tuned", Path(a.tuned) / "runs_tuned", st), ("stageA", Path(a.src) / "runs", a.img_size)):
        todo = [s for s in a.seeds if (base / f"{ENC}_s{s}" / "best_state.pt").exists()
                and not all((raw / f"pointing_{name}_s{s}_{m}.csv").exists() for m in ("gradcam", "ig"))]
        if not todo:
            continue
        mm, geo, pos = image_cache(nih, boxes.row.to_numpy(), size)
        bx = boxes.assign(row=boxes.row.map(pos))
        for s in todo:
            model = fin.load_clf(base / f"{ENC}_s{s}" / "best_state.pt", ENC, size, device)
            layer = cam_target_layer(model)
            for meth in ("gradcam", "ig"):
                f = raw / f"pointing_{name}_s{s}_{meth}.csv"
                if f.exists():
                    continue
                t = time.time()
                m = make_method(meth, model, ENC, layer)
                try:
                    d = pointing(m, bx, mm, geo, device)
                finally:
                    m.remove()
                d.assign(size=size).to_csv(f, index=False)
                log(f"seeds: {name} s{s} {meth}: hit {d.hit.mean():.3f} ({(time.time() - t) / 60:.1f} min)")
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None


# ============================================================================== GPU job: deletion / insertion (T42 raw)
@torch.no_grad()
def del_ins(model, x01: torch.Tensor, blur: torch.Tensor, sal: np.ndarray, j: int, fr: np.ndarray):
    H, W = sal.shape
    rank = np.empty(H * W, np.int64)
    rank[np.argsort(-sal.ravel(), kind="stable")] = np.arange(H * W)
    rank_t = torch.from_numpy(rank.reshape(1, 1, H, W)).to(x01.device)
    k = torch.from_numpy(np.round(fr * H * W).astype(np.int64)).view(-1, 1, 1, 1).to(x01.device)
    mask = rank_t < k  # (S,1,H,W): True where the pixel has been removed (deletion) or restored (insertion)
    fill = x01.mean()
    d = torch.where(mask, fill, x01)
    i = torch.where(mask, x01, blur)
    pd_ = torch.sigmoid(model(norm(d)).float()[:, j]).cpu().numpy()
    pi_ = torch.sigmoid(model(norm(i)).float()[:, j]).cpu().numpy()
    return pd_, pi_


def job_deletion(a, device, nih, raw: Path):
    import torchvision.transforms.functional as TF

    st = rv.tuned_size(a)
    specs = [(f"tuned{st}", Path(a.tuned) / "runs_tuned" / f"{ENC}_s{a.xai_seed}", ENC, st)]
    specs += [(f"stageA_{e}", Path(a.src) / "runs" / f"{e}_s{a.xai_seed}", e, a.img_size) for e in DEL_ENCODERS]
    fr = np.linspace(0, 1, a.del_steps + 1)
    for name, rd, enc, size in specs:
        f = raw / f"deletion_{name}.csv"
        if f.exists() or not (rd / "best_state.pt").exists():
            continue
        t = time.time()
        pr = np.load(rd / "preds.npz")
        p = sigmoid(pr["test_logits"].astype(np.float32))
        rows = pr["test_rows"]
        cand = np.where(p.max(1) > 0.5)[0]
        sel = np.random.default_rng(0).choice(cand, min(a.n_del, len(cand)), replace=False) if len(cand) else np.array([], int)
        mm, geo, pos = image_cache(nih, rows[sel], size)
        model = fin.load_clf(rd / "best_state.pt", enc, size, device)
        layer = cam_target_layer(model)
        meths = {m: make_method(m, model, enc, layer) for m in ("gradcam", "ig")}
        sigma = size / 20.0
        ks = 2 * int(3 * sigma) + 1
        res = []
        try:
            for n_, i in enumerate(sel):
                j = int(p[i].argmax())
                x01 = x01_of(mm, pos, [rows[i]], device)
                maps = {m: meths[m](norm(x01), j)[0] for m in meths}
                g = torch.Generator().manual_seed(int(n_))
                maps["random"] = F.avg_pool2d(torch.rand(1, 1, size, size, generator=g), 15, stride=1, padding=7,
                                              count_include_pad=False)[0, 0].numpy()
                blur = TF.gaussian_blur(x01, kernel_size=[ks, ks], sigma=[sigma, sigma])
                for m, s in maps.items():
                    dc, ic = del_ins(model, x01, blur, np.asarray(s, np.float32), j, fr)
                    res.append({"index": int(i), "row": int(rows[i]), "label_index": j, "method": m, "p_orig": float(dc[0]),
                                "deletion_auc": float(TRAPZ(dc, fr)), "insertion_auc": float(TRAPZ(ic, fr))})
        finally:
            for m in meths.values():
                m.remove()
        d = pd.DataFrame(res)
        d.to_csv(f, index=False)
        if len(d):
            log(f"deletion: {name}: " + "; ".join(f"{m} del {g.deletion_auc.mean():.3f} ins {g.insertion_auc.mean():.3f}"
                                                  for m, g in d.groupby("method")) + f" ({(time.time() - t) / 60:.1f} min)")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None


# ============================================================================== GPU job: PGD against the tuned ensemble (T44 raw)
def pgd(models, x0: torch.Tensor, y: torch.Tensor, eps: float, steps: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device=x0.device).manual_seed(seed)
    xa = (x0 + (torch.rand(x0.shape, generator=g, device=x0.device) * 2 - 1) * eps).clamp(0, 1)
    alpha = eps / 4
    for _ in range(steps):
        xa.requires_grad_(True)
        pm = torch.stack([torch.sigmoid(m(norm(xa)).float()) for m in models]).mean(0).clamp(1e-6, 1 - 1e-6)
        (gr,) = torch.autograd.grad(F.binary_cross_entropy(pm, y), xa)
        xa = xa.detach() + alpha * gr.sign()
        xa = torch.min(torch.max(xa, x0 - eps), x0 + eps).clamp(0, 1)
    return xa.detach()


def pgd_sample(a, nih, P) -> np.ndarray:
    n = len(P["test_rows"])
    return np.sort(np.random.default_rng(SAMPLE_SEED).choice(n, min(a.pgd_n, n), replace=False))


def job_pgd(a, device, nih, raw: Path):
    st = rv.tuned_size(a)
    dirs = fin.run_dirs(a, "tuned")
    if not dirs:
        return
    P = rv.load_preds(dirs)
    sel = pgd_sample(a, nih, P)
    rows, y = P["test_rows"][sel], P["yt"][sel]
    todo = [e for e in [0.0] + list(a.pgd_eps) if not (raw / f"pgd_eps{e:g}.npz").exists()]
    if not todo:
        return
    mm, geo, pos = image_cache(nih, rows, st)
    models = [fin.load_clf(d / "best_state.pt", ENC, st, device) for d in dirs]
    for m in models:
        m.requires_grad_(False)
    for eps in todo:
        t = time.time()
        probs = np.zeros((len(models), len(sel), len(NIH_LABELS)), np.float32)
        for b in range(0, len(sel), a.pgd_batch):
            idx = np.arange(b, min(b + a.pgd_batch, len(sel)))
            x0 = x01_of(mm, pos, rows[idx], device)
            xa = pgd(models, x0, torch.from_numpy(y[idx]).float().to(device), eps / 255.0, a.pgd_steps, seed=b) if eps > 0 else x0
            with torch.no_grad():
                for k, m in enumerate(models):
                    probs[k, idx] = torch.sigmoid(m(norm(xa)).float()).cpu().numpy()
        np.savez_compressed(raw / f"pgd_eps{eps:g}.npz", probs=probs.astype(np.float16), sel=sel, rows=rows, eps=eps)
        log(f"pgd: eps {eps:g}/255 done on {len(sel)} images ({(time.time() - t) / 60:.1f} min)")


# ============================================================================== evidence files; Qwen rerun only if absent (T43 raw)
def find_evidence(a) -> tuple[Path, Path] | None:
    roots = [Path(a.fm_root)] if a.fm_root else [Path("/kaggle/input")]
    for r in roots:
        for v in sorted(glob.glob(str(r / "**" / "evidence_vlm.csv"), recursive=True)):
            c = Path(v).with_name("evidence_classifier.csv")
            if c.exists():
                return Path(v), c
    return None


def job_vlm(a, device, nih, boxes, raw: Path):
    if find_evidence(a) or (raw / "evidence_classifier.csv").exists():
        return
    import run_fm_benchmark as fmb

    t = time.time()
    if not (raw / "evidence_vlm.csv").exists():
        vlm = fmb.VLM(device, a.vlm_id, size=a.vlm_size)

        def load_img(r):
            img, g = dp.load_and_normalize(nih["image_path"].iloc[r.row], size=a.vlm_size, return_geometry=True)
            return img, box_to_input_frame(r.x, r.y, r.w, r.h, np.array(g, dtype=np.float32))

        box_evidence_test(lambda b, lab: vlm.p_yes(b[:, 0].numpy(), lab), boxes, load_img, NIH_LABELS).to_csv(raw / "evidence_vlm.csv", index=False)
        del vlm
        torch.cuda.empty_cache() if device.type == "cuda" else None
        log(f"vlm: evidence test rerun on {len(boxes)} boxes ({(time.time() - t) / 60:.1f} min)")
    mm, geo, pos = image_cache(nih, boxes.row.to_numpy(), a.img_size)
    res = []
    for s in a.seeds:
        pt = Path(a.src) / "runs" / f"{ENC}_s{s}" / "best_state.pt"
        if not pt.exists():
            continue
        model = fin.load_clf(pt, ENC, a.img_size, device)

        def prob(b, lab, model=model):
            return torch.sigmoid(model(norm(b.to(device))).float()[:, NIH_LABELS.index(lab)]).cpu().numpy()

        ev = box_evidence_test(prob, boxes, lambda r: (mm[pos[int(r.row)]].astype(np.float32) / 255.0,
                                                      box_to_input_frame(r.x, r.y, r.w, r.h, geo[pos[int(r.row)]])), NIH_LABELS)
        res.append(ev.assign(seed=s))
    if res:
        pd.concat(res).to_csv(raw / "evidence_classifier.csv", index=False)


# ============================================================================== CPU tables
def t40(a, nih: pd.DataFrame, boxes: pd.DataFrame, raw: Path, out: Path):
    pid = dict(zip(nih["image_id"], nih["patient_id"]))
    rows, rows_b = [], []
    for name in ("tuned", "stageA"):
        D = {}
        for meth in ("gradcam", "ig"):
            per = {s: pd.read_csv(raw / f"pointing_{name}_s{s}_{meth}.csv").set_index("box_id") for s in a.seeds
                   if (raw / f"pointing_{name}_s{s}_{meth}.csv").exists()}
            if len(per) < 2:
                continue
            D[meth] = per
            ids = sorted(set.intersection(*[set(d.index) for d in per.values()]))
            H = np.stack([per[s].loc[ids, "hit"].astype(bool).to_numpy() for s in per], 1)
            g = np.array([pid.get(i, i) for i in per[next(iter(per))].loc[ids, "image_id"]])
            size = int(per[next(iter(per))]["size"].iloc[0])
            for k, s in enumerate(per):
                m, lo, hi = cluster_ci(H[:, k], g, a.n_boot, seed=k)
                rows.append({"model": name, "method": meth, "part": "per seed", "seed": s, "n": len(ids), "hit_rate": m,
                             "ci95_low": lo, "ci95_high": hi})
            rates = H.mean(0)
            dist = []
            ss = list(per)
            for i1 in range(len(ss)):
                for i2 in range(i1 + 1, len(ss)):
                    a1, a2 = per[ss[i1]].loc[ids], per[ss[i2]].loc[ids]
                    dist.append(np.hypot(a1.px.to_numpy() - a2.px.to_numpy(), a1.py.to_numpy() - a2.py.to_numpy()) / size)
            dist = np.concatenate(dist) if dist else np.array([np.nan])
            rows.append({"model": name, "method": meth, "part": "across seeds", "seed": "all", "n": len(ids),
                         "hit_rate": float(rates.mean()), "sd_across_seeds": float(rates.std(ddof=1)),
                         "min_across_seeds": float(rates.min()), "max_across_seeds": float(rates.max()),
                         "fleiss_kappa_hit": rv.fleiss_kappa_binary(H) if H.shape[1] == 3 else np.nan,
                         "frac_boxes_all_seeds_agree": float((H.all(1) | (~H).all(1)).mean()),
                         "mean_max_distance_frac_of_side": float(np.nanmean(dist)),
                         "frac_max_within_10pct_of_side": float(np.nanmean(dist <= 0.10))})
            lab = per[next(iter(per))].loc[ids, "label"].to_numpy()
            for f in sorted(set(lab)):
                sel = lab == f
                for k, s in enumerate(per):
                    rows_b.append({"model": name, "method": meth, "seed": s, "finding": f, "n": int(sel.sum()),
                                   "hit_rate": float(H[sel, k].mean())})
        if "gradcam" in D and "ig" in D:
            for s in sorted(set(D["gradcam"]) & set(D["ig"])):
                gc, ig = D["gradcam"][s], D["ig"][s]
                ids = sorted(set(gc.index) & set(ig.index))
                dlt = ig.loc[ids, "hit"].astype(float).to_numpy() - gc.loc[ids, "hit"].astype(float).to_numpy()
                g = np.array([pid.get(i, i) for i in gc.loc[ids, "image_id"]])
                m, lo, hi = cluster_ci(dlt, g, a.n_boot, seed=100 + s)
                rows.append({"model": name, "method": "ig - gradcam", "part": "difference per seed", "seed": s, "n": len(ids),
                             "hit_rate": m, "ci95_low": lo, "ci95_high": hi})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T40_saliency_seed_variability.csv", index=False)
    pd.DataFrame(rows_b).to_csv(out / "tables" / "T40b_saliency_seed_by_finding.csv", index=False)
    return t


def t41(a, out: Path):
    rows = []
    for f in sorted((Path(a.finalized) / "xai_methods").glob("pointing_*.csv")):
        model, meth = f.stem[len("pointing_"):].rsplit("_", 1)
        d = pd.read_csv(f)
        for lab, g in d.groupby("label"):
            rows.append({"model": model, "method": meth, "finding": lab, "n": len(g), "hit_rate": float(g.hit.mean()),
                         "chance": float(g.chance_hit.mean()) if "chance_hit" in g else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T41_pointing_by_finding.csv", index=False)
    return t


def t42(a, nih: pd.DataFrame, raw: Path, out: Path):
    pid = nih["patient_id"].to_numpy()
    rows = []
    for f in sorted(raw.glob("deletion_*.csv")):
        d = pd.read_csv(f)
        if not len(d):
            continue
        name = f.stem[len("deletion_"):]
        W = {m: g.set_index("index") for m, g in d.groupby("method")}
        for m, g in W.items():
            grp = pid[g["row"].to_numpy()]
            for c in ("deletion_auc", "insertion_auc"):
                mu, lo, hi = cluster_ci(g[c].to_numpy(), grp, a.n_boot, seed=1)
                rows.append({"model": name, "method": m, "metric": c, "contrast": "mean", "n": len(g), "estimate": mu,
                             "ci95_low": lo, "ci95_high": hi})
        for m1, m2 in (("gradcam", "random"), ("ig", "random"), ("ig", "gradcam")):
            if m1 not in W or m2 not in W:
                continue
            ids = sorted(set(W[m1].index) & set(W[m2].index))
            grp = pid[W[m1].loc[ids, "row"].to_numpy()]
            for c in ("deletion_auc", "insertion_auc"):
                dl = W[m1].loc[ids, c].to_numpy() - W[m2].loc[ids, c].to_numpy()
                mu, lo, hi = cluster_ci(dl, grp, a.n_boot, seed=2)
                better = (dl < 0) if c == "deletion_auc" else (dl > 0)
                rows.append({"model": name, "method": f"{m1} - {m2}", "metric": c, "contrast": "paired difference", "n": len(ids),
                             "estimate": mu, "ci95_low": lo, "ci95_high": hi, "frac_images_first_better": float(better.mean())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T42_deletion_insertion.csv", index=False)
    return t


def t43(a, nih: pd.DataFrame, raw: Path, out: Path):
    from scipy.stats import wilcoxon

    found = find_evidence(a)
    fv, fc = found if found else (raw / "evidence_vlm.csv", raw / "evidence_classifier.csv")
    if not (fv.exists() and fc.exists()):
        return None
    v = pd.read_csv(fv)
    c = pd.read_csv(fc)
    if "seed" in c:
        c = c.groupby(["box_id", "image_id", "label"], as_index=False)[["p_orig", "p_box_masked", "p_moved_mask"]].mean()
    for d in (v, c):
        d["drop_box"], d["drop_moved"] = d.p_orig - d.p_box_masked, d.p_orig - d.p_moved_mask
        d["net"] = d.drop_box - d.drop_moved
        d["rel_drop_box"] = d.drop_box / d.p_orig.clip(lower=1e-6)
    m = v.merge(c, on=["box_id", "image_id", "label"], suffixes=("_vlm", "_clf"))
    pid = dict(zip(nih["image_id"], nih["patient_id"]))
    g = np.array([pid.get(i, i) for i in m.image_id])
    rows = []
    for q in ("drop_box", "net", "rel_drop_box"):
        for who in ("vlm", "clf"):
            mu, lo, hi = cluster_ci(m[f"{q}_{who}"].to_numpy(), g, a.n_boot, seed=3)
            rows.append({"quantity": q, "model": {"vlm": "Qwen2.5-VL-3B (zero-shot)", "clf": "ConvNeXt-T Stage A (3 seeds)"}[who],
                         "n_boxes": len(m), "estimate": mu, "ci95_low": lo, "ci95_high": hi})
        dl = m[f"{q}_vlm"].to_numpy() - m[f"{q}_clf"].to_numpy()
        mu, lo, hi = cluster_ci(dl, g, a.n_boot, seed=4)
        p = float(wilcoxon(dl).pvalue) if np.any(dl != 0) else 1.0
        rows.append({"quantity": q, "model": "Qwen minus ConvNeXt-T (paired)", "n_boxes": len(m), "estimate": mu, "ci95_low": lo,
                     "ci95_high": hi, "wilcoxon_p": p, "source": "notebook 06/07 per-box files" if found else "rerun in notebook 12"})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T43_evidence_paired.csv", index=False)
    return t


def macro_ci(y, p, groups, cols, n_boot, seed):
    wa = WeightedAUC(y[:, cols], p[:, cols])
    est = float(np.nanmean(wa()))
    bs = np.array([np.nanmean(wa(w)) for w in patient_boot_weights(groups, n_boot, seed)])
    return est, bs


def t44(a, nih: pd.DataFrame, raw: Path, out: Path):
    dirs = fin.run_dirs(a, "tuned")
    if not dirs or not (raw / "pgd_eps0.npz").exists():
        return None
    P = rv.load_preds(dirs)
    sel = pgd_sample(a, nih, P)
    y, thr = P["yt"][sel], P["thr"]
    cut = float(np.quantile(rx.scores(P["val_seeds"], thr)["mean binary entropy"], 0.2))
    groups = nih["patient_id"].to_numpy()[P["test_rows"][sel]]
    cols = [j for j in range(y.shape[1]) if a.min_pos_pgd <= y[:, j].sum() <= len(y) - a.min_pos_pgd]
    clean = np.load(raw / "pgd_eps0.npz")["probs"].astype(np.float32)
    e0, b0 = macro_ci(y, clean.mean(0), groups, cols, a.n_boot, seed=7)
    rows = []
    for f in sorted(raw.glob("pgd_eps*.npz"), key=lambda f: float(np.load(f)["eps"])):
        z = np.load(f)
        ps = z["probs"].astype(np.float32)
        p = ps.mean(0)
        e, b = macro_ci(y, p, groups, cols, a.n_boot, seed=7)
        calls = p >= thr
        sens = np.nanmean([calls[y[:, j] == 1, j].mean() for j in cols])
        spec = np.nanmean([(~calls[y[:, j] == 0, j]).mean() for j in cols])
        sc = rx.scores(ps, thr)["mean binary entropy"]
        flips = (calls != (clean.mean(0) >= thr)).any(1).mean()
        rows.append({"eps_over_255": float(z["eps"]), "n_images": len(sel), "n_findings": len(cols), "macro_auroc": e,
                     "ci95_low": float(np.percentile(b, 2.5)), "ci95_high": float(np.percentile(b, 97.5)),
                     "auroc_change_vs_clean": e - e0, "change_ci95_low": float(np.percentile(b - b0, 2.5)),
                     "change_ci95_high": float(np.percentile(b - b0, 97.5)), "mean_sensitivity": float(sens),
                     "mean_specificity": float(spec), "deferred_entropy": float((sc < cut).mean()),
                     "mean_entropy_score": float(sc.mean()), "frac_images_any_call_changed": float(flips)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T44_adversarial_pgd.csv", index=False)
    return t


def t45(a, nih: pd.DataFrame, out: Path):
    rows = []
    for model, (dirs, _) in rv.model_dirs(a).items():
        if not dirs:
            continue
        P = rv.load_preds(dirs)
        r = P["test_rows"]
        y, p, thr = P["yt"], P["test"], P["thr"]
        sub = nih.iloc[r]
        groups = sub["patient_id"].to_numpy()
        age = pd.to_numeric(sub["age"], errors="coerce").to_numpy()
        var = {"sex": sub["sex"].astype(str).to_numpy(), "view": sub["view"].astype(str).to_numpy(),
               "age": np.select([(age >= lo) & (age < hi) for lo, hi, _ in AGE_BANDS], [b for _, _, b in AGE_BANDS], "unknown")}
        levels = {"sex": ["M", "F"], "view": ["PA", "AP"], "age": [b for _, _, b in AGE_BANDS]}
        calls = p >= thr
        W = list(patient_boot_weights(groups, a.n_boot, seed=11))
        for v, labs in levels.items():
            masks = {l_: var[v] == l_ for l_ in labs if (var[v] == l_).sum() > 0}
            if len(masks) < 2:
                continue
            cols = [j for j in range(y.shape[1]) if all(a.min_pos_sub <= y[m_, j].sum() <= m_.sum() - a.min_pos_sub for m_ in masks.values())]
            if not cols:
                continue
            est, boot = {}, {}
            for l_, m_ in masks.items():
                wa = WeightedAUC(y[m_][:, cols], p[m_][:, cols])
                yc, cc = y[m_][:, cols], calls[m_][:, cols]

                def ss(w, yc=yc, cc=cc):
                    w = np.ones(len(yc)) if w is None else w
                    tp = (w[:, None] * (yc & cc)).sum(0); fn = (w[:, None] * (yc & ~cc)).sum(0)
                    fp = (w[:, None] * (~yc.astype(bool) & cc)).sum(0); tn = (w[:, None] * (~yc.astype(bool) & ~cc)).sum(0)
                    return float(np.nanmean(tp / np.maximum(tp + fn, 1e-9))), float(np.nanmean(fp / np.maximum(fp + tn, 1e-9)))

                se, fpr = ss(None)
                est[l_] = (float(np.nanmean(wa())), se, fpr)
                boot[l_] = np.array([(np.nanmean(wa(w[m_])), *ss(w[m_])) for w in W])
                rows.append({"model": model, "variable": v, "level": l_, "n_images": int(m_.sum()),
                             "n_patients": int(len(np.unique(groups[m_]))), "n_findings": len(cols),
                             "findings": "; ".join(NIH_LABELS[j] for j in cols), "macro_auroc": est[l_][0],
                             "auroc_ci95_low": float(np.percentile(boot[l_][:, 0], 2.5)),
                             "auroc_ci95_high": float(np.percentile(boot[l_][:, 0], 97.5)),
                             "mean_sensitivity": se, "mean_fpr": fpr, "mean_findings_per_image": float(yc.sum(1).mean())})
            ref = labs[0] if v != "age" else ">=60"
            for l_ in masks:
                if l_ == ref:
                    continue
                for k, q in enumerate(("macro_auroc", "mean_sensitivity", "mean_fpr")):
                    dlt = boot[l_][:, k] - boot[ref][:, k]
                    rows.append({"model": model, "variable": v, "level": f"{l_} minus {ref}", "quantity": q,
                                 "gap": est[l_][k] - est[ref][k], "gap_ci95_low": float(np.nanpercentile(dlt, 2.5)),
                                 "gap_ci95_high": float(np.nanpercentile(dlt, 97.5))})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T45_nih_subgroups.csv", index=False)
    return t


# ============================================================================== workers and main
def run_worker(a, device, order):
    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    nih = read_nih(a, out)
    boxes = nih_boxes(a, nih)
    for job in order:
        if not roe.claim(out, f"x12_{job}"):
            continue
        log(f"job {job} started")
        try:
            {"seeds": lambda: job_seeds(a, device, nih, boxes, raw), "deletion": lambda: job_deletion(a, device, nih, raw),
             "pgd": lambda: job_pgd(a, device, nih, raw), "vlm": lambda: job_vlm(a, device, nih, boxes, raw)}[job]()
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


def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--finalized", required=True)
    ap.add_argument("--fm-root", default=None, help="folder holding vlm/evidence_vlm.csv (default: search /kaggle/input)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--xai-seed", type=int, default=13)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-del", type=int, default=400)
    ap.add_argument("--del-steps", type=int, default=20)
    ap.add_argument("--pgd-n", type=int, default=2000)
    ap.add_argument("--pgd-eps", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    ap.add_argument("--pgd-steps", type=int, default=10)
    ap.add_argument("--pgd-batch", type=int, default=16)
    ap.add_argument("--vlm-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--vlm-size", type=int, default=448)
    ap.add_argument("--min-pos-pgd", type=int, default=5)
    ap.add_argument("--min-pos-sub", type=int, default=20)
    ap.add_argument("--max-boxes", type=int, default=None, help="smoke tests only")
    ap.add_argument("--analysis-only", action="store_true")
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--job-order", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.t0:
        T0 = a.t0
    fin.T0 = rx.T0 = rv.T0 = roe.T0 = T0
    if a.worker_id is not None:
        WORKER = f"[gpu {a.worker_id}]"
    out = Path(a.out)
    for d in ("tables", "manifests", "raw"):
        (out / d).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.phase == "worker":
        run_worker(a, device, a.job_order.split(","))
        return
    for f in (Path(a.src) / "manifests").glob("nih_manifest.*"):
        if not (out / "manifests" / f.name).exists():
            shutil.copy2(f, out / "manifests" / f.name)
        relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    nih = read_nih(a, out)
    boxes = nih_boxes(a, nih)
    ev = find_evidence(a)
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpus": [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())], "numpy": np.__version__, "pandas": pd.__version__}
    for mod in ("timm", "torchvision", "transformers", "scipy", "sklearn"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    summary = {"errors": {}, "environment": env, "n_boxes": int(len(boxes)), "evidence_files": [str(p) for p in ev] if ev else None,
               "pre_specified": {"pgd_eps_over_255": a.pgd_eps, "pgd_steps": a.pgd_steps, "pgd_n": a.pgd_n, "n_del": a.n_del,
                                 "del_steps": a.del_steps, "seeds": a.seeds, "sample_seed": SAMPLE_SEED}}
    procs = []
    if not a.analysis_only:
        jobs = ["seeds", "pgd", "deletion", "vlm"]
        n_gpu = torch.cuda.device_count()
        procs = spawn(argv, n_gpu, jobs) if n_gpu > 0 else []
        if not procs:
            run_worker(a, device, jobs)
    t = time.time()
    try:
        r = t45(a, nih, out)
        summary["T45"] = f"{len(r)} rows"
    except Exception as e:
        traceback.print_exc()
        summary["errors"]["T45"] = repr(e)
    log(f"T45 done ({(time.time() - t) / 60:.1f} min)")
    summary["worker_exit_codes"] = [p.wait() for p in procs]
    raw = out / "raw"
    for name, fn in (("T40", lambda: t40(a, nih, boxes, raw, out)), ("T41", lambda: t41(a, out)), ("T42", lambda: t42(a, nih, raw, out)),
                     ("T43", lambda: t43(a, nih, raw, out)), ("T44", lambda: t44(a, nih, raw, out))):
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
    (out / "summary_revision2.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
