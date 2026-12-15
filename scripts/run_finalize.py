#!/usr/bin/env python
"""Notebook 05: finalise the open-data experiments (Kaggle, GPU T4 x2).

    python scripts/run_finalize.py --src <nb01>/results --tuned <nb04>/results --out /kaggle/working/results

Worker jobs (one worker process per GPU claims them; each job is independent and resumable):
  r224_s<seed>  Resolution ablation. The search (nb04) chose 320 px; the tuned hyperparameters are retrained at
                Stage A's 224 px with the same protocol, so the tuned-vs-Stage-A gain can be split into a
                hyperparameter part (same 224 px) and a resolution part (same hyperparameters).
  xai           Saliency methods compared under one protocol (pointing game on the 984 expert boxes + occlusion):
                Grad-CAM, Grad-CAM++, Integrated Gradients for ConvNeXt-T, DenseNet-121, ViT-B, DINOv2 (Stage A,
                seed 13) and the tuned ConvNeXt-T; attention rollout added for the two ViTs.
  fusion        Capacity control for nb03's fusion result: the cross-attention head trained and tested with every
                metadata input masked, against image-only and cross-attention with metadata (frozen features).
  robust        Acquisition-shift robustness: 7 corruptions x 2 severities on a fixed 10,000-image test sample,
                Stage-A and tuned ConvNeXt-T (3 seeds each); logits saved for the parent.
Parent (CPU, while the workers use the GPUs):
  headline      The nb02 re-analysis rerun with the tuned model added (T1-T8, T11c), fairness now also by view.
  conformal     QA deferral with a finite-sample guarantee on the risk of accepted cases (agents.conformal).
  iu_deferral   The NIH-calibrated deferral rule applied unchanged to the external IU set.
Then: T16 resolution ablation, T17 saliency methods, T18 fusion control, T19 robustness, T20 conformal,
T21 IU deferral, figures F10-F12, summary_finalize.json.
"""
from __future__ import annotations

import argparse
import copy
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
import reanalyze  # noqa: E402
import run_hpo as hpo  # noqa: E402
import run_open_experiments as roe  # noqa: E402
import run_stage_bd as sbd  # noqa: E402
from medagent_fm.agents.conformal import calibrate_selective, evaluate_selective  # noqa: E402
from medagent_fm.agents.evaluate import case_margin, delta_for_target, recentre  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.cache import build_cache, open_cache  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import IU_FROM_NIH, NIH_LABELS, macro_auc, sigmoid, style, youden_threshold  # noqa: E402
from medagent_fm.eval.metrics import expected_calibration_error, holm_bonferroni, paired_macro_auc_diff  # noqa: E402
from medagent_fm.models.classifier import ImageClassifier, cam_target_layer  # noqa: E402
from medagent_fm.xai.benchmark import cluster_boot_mean, load_test_boxes, mcnemar_exact  # noqa: E402
from medagent_fm.xai.methods import make_method, occlusion_method, pointing_game_method  # noqa: E402

T0 = time.time()
WORKER = ""
ENC = "convnext_tiny"
CORRUPTIONS = {"noise": (0.03, 0.08), "blur": (1.0, 2.5), "contrast": (0.6, 0.3), "gamma": (1.5, 2.5),
               "jpeg": (30, 10), "lowres": (0.5, 0.25), "rotate": (10.0, 20.0)}
XAI_ENCODERS = ["convnext_tiny", "densenet121", "vit_base", "dinov2_vitb14"]
VIT = ("vit_base", "dinov2_vitb14")


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *a, flush=True)


# ------------------------------------------------------------------------------------------- shared helpers
def tuned_params(a) -> dict:
    s = Path(a.tuned) / "summary_hpo.json"
    if s.exists():
        bp = json.loads(s.read_text()).get("plan", {}).get("best_params")
        if bp:
            return bp
    m = json.loads(next((Path(a.tuned) / "runs_tuned").glob(f"{ENC}_s*/metrics.json")).read_text())
    return {k: m[k] for k in ("lr", "weight_decay", "batch_size", "img_size", "loss")}


def load_clf(pt: Path, enc: str, size: int, device) -> ImageClassifier:
    m = ImageClassifier(enc, len(NIH_LABELS), pretrained=False, img_size=size)
    sd = torch.load(pt, map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.to(device).eval()


def run_dirs(a, which: str) -> list[Path]:
    if which == "stage_a":
        base = Path(a.src) / "runs"
    elif which == "tuned":
        base = Path(a.tuned) / "runs_tuned"
    else:
        base = Path(a.out) / "r224" / "runs_tuned"
    return [base / f"{ENC}_s{s}" for s in a.seeds if (base / f"{ENC}_s{s}" / "preds.npz").exists()]


def ens(dirs: list[Path], split: str) -> np.ndarray:
    return np.mean([sigmoid(np.load(d / "preds.npz")[f"{split}_logits"].astype(np.float32)) for d in dirs], 0)


def tuned_cache(a, data, size: int) -> tuple[Path, np.ndarray]:
    """uint8 cache of the NIH test rows at the tuned size; returns (prefix, full-row -> cache-position map)."""
    nih = data["nih"]
    test = np.where(nih["split"].to_numpy() == "test")[0]
    pos = np.full(len(nih), -1, dtype=np.int64)
    pos[test] = np.arange(len(test))
    if size == a.img_size:
        return Path(data["nih_cache"]), np.arange(len(nih))
    pref = Path(a.cache_dir) / f"nih_{size}_test"
    meta = Path(str(pref) + "_meta.json")
    if not (meta.exists() and json.loads(meta.read_text())["n"] == len(test)):
        log(f"caching {len(test)} NIH test images at {size}px")
        build_cache(nih["image_path"].to_numpy()[test].tolist(), pref, size=size, workers=a.cache_workers)
    return pref, pos


def robust_rows(a, data) -> np.ndarray:
    test = np.where(data["nih"]["split"].to_numpy() == "test")[0]
    n = min(a.robust_n, len(test))
    return np.sort(np.random.default_rng(11).choice(test, n, replace=False))


# ------------------------------------------------------------------------------------------- job: r224
def job_r224(a, data, device, seed: int):
    b = copy.copy(a)
    b.out, b.seeds, b.encoder = str(Path(a.out) / "r224"), [seed], ENC
    hp = dict(tuned_params(a))
    hp["img_size"] = a.img_size
    plan = {"best_params": hp, "final_cache": str(data["nih_cache"]), "final_iu_cache": str(data["iu_cache"]),
            "final_epoch_seconds": a.epoch_s_224}
    hpo.T0 = T0
    hpo.WORKER = WORKER
    hpo.run_final_worker(b, data, device, plan)


# ------------------------------------------------------------------------------------------- job: xai
def job_xai(a, data, device):
    nih = data["nih"]
    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    if bbox_f is None:
        raise RuntimeError("BBox_List_2017.csv not found")
    boxes = load_test_boxes(str(bbox_f), nih, NIH_LABELS)
    if a.max_boxes:
        boxes = boxes.head(a.max_boxes)
    hp = tuned_params(a)
    size_t = int(hp["img_size"])
    pref_t, pos_t = tuned_cache(a, data, size_t)
    mm224, geo224, _ = open_cache(data["nih_cache"])
    mmt, geot, _ = open_cache(pref_t)
    specs = [(e, Path(a.src) / "runs" / f"{e}_s{a.xai_seed}", e, a.img_size) for e in XAI_ENCODERS]
    specs.append((f"{ENC}-tuned{size_t}", Path(a.tuned) / "runs_tuned" / f"{ENC}_s{a.xai_seed}", ENC, size_t))
    xdir = Path(a.out) / "xai_methods"
    xdir.mkdir(parents=True, exist_ok=True)
    for name, rd, enc, size in specs:
        if not (rd / "best_state.pt").exists():
            log(f"xai: no weights for {name}; skipped")
            continue
        methods = ["gradcam", "gradcampp", "ig"] + (["rollout"] if enc in VIT else [])
        todo = [m for m in methods if not (xdir / f"occlusion_{name}_{m}.csv").exists()]
        if not todo:
            continue
        model = load_clf(rd / "best_state.pt", enc, size, device)
        layer = cam_target_layer(model)
        pr = np.load(rd / "preds.npz")
        p = sigmoid(pr["test_logits"].astype(np.float32))
        if size == a.img_size:
            mm, geo, bx, rows = mm224, geo224, boxes, pr["test_rows"]
        else:
            mm, geo, bx, rows = mmt, geot, boxes.assign(row=pos_t[boxes.row.to_numpy()]), pos_t[pr["test_rows"]]
        for meth in todo:
            t = time.time()
            m = make_method(meth, model, enc, layer)
            try:
                pg = pointing_game_method(m, bx, mm, geo, size, NIH_LABELS, device)
                occ = occlusion_method(model, m, mm, rows, p, device, n_images=a.n_occlusion, min_p=0.5)
            finally:
                m.remove()
            pg.to_csv(xdir / f"pointing_{name}_{meth}.csv", index=False)
            occ.to_csv(xdir / f"occlusion_{name}_{meth}.csv", index=False)
            log(f"xai: {name} {meth}: hit {pg.hit.mean():.3f} on {len(pg)} boxes, occlusion n={len(occ)} ({(time.time() - t) / 60:.1f} min)")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None


# ------------------------------------------------------------------------------------------- job: fusion
def job_fusion(a, data, device):
    nih = data["nih"]
    split = nih["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    yall = roe.nih_label_matrix(nih["raw_labels"]).astype(np.float32)
    meta, present, info = sbd.build_metadata(a, nih)
    mv = [v for v in sbd.META_VARS if v in meta]
    if not mv:
        raise RuntimeError("no metadata variables available")
    fdir = Path(a.out) / "fusion_ctrl"
    fdir.mkdir(parents=True, exist_ok=True)
    y = torch.as_tensor(yall, device=device)
    pm = {k: torch.as_tensor(v, device=device) for k, v in present.items()}
    p_masked = {k: torch.zeros_like(v) for k, v in pm.items()}
    ones = {"image": torch.ones(len(nih), dtype=torch.bool, device=device)}
    configs = [("image_only", ["image"], "concat", pm),
               ("cross_attn_meta", ["image"] + mv, "cross_attn", pm),
               ("cross_attn_meta_masked", ["image"] + mv, "cross_attn", p_masked)]
    for seed in a.seeds:
        if not (Path(a.src) / "runs" / f"{ENC}_s{seed}" / "best_state.pt").exists():
            continue
        feats, logits = sbd.extract_features(a, data, ENC, seed, device, Path(a.cache_dir) / "features")
        al = sbd.check_alignment(Path(a.src), ENC, seed, logits)
        X = {k: torch.as_tensor(v, device=device) for k, v in meta.items()} | {"image": torch.as_tensor(np.array(feats), device=device)}
        for name, mods, fusion, P in configs:
            f = fdir / f"{name}_s{seed}.npz"
            if f.exists():
                continue
            t = time.time()
            r = sbd.train_head({"name": name, "mods": mods, "fusion": fusion, "dropout": 0.0}, X, P | ones, y, idx, seed, a, device)
            np.savez_compressed(f, test_logits=r["test_logits"].astype(np.float16), val_logits=r["val_logits"].astype(np.float16),
                                val_auc=r["val_auc"], epochs=r["epochs"], alignment_r=al["pearson_r"])
            log(f"fusion control: {name} s{seed}: val macro-AUROC {r['val_auc']:.4f} ({time.time() - t:.0f}s)")
        del X
        torch.cuda.empty_cache() if device.type == "cuda" else None


# ------------------------------------------------------------------------------------------- job: robust
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def corrupt(x: torch.Tensor, kind: str, level: float, gen: torch.Generator) -> torch.Tensor:
    """x: (B, 1, H, W) float in [0, 1] on any device; deterministic given gen."""
    import torch.nn.functional as F

    b, _, h, w = x.shape
    if kind == "noise":
        x = x + level * torch.randn(x.shape, generator=gen).to(x.device)
    elif kind == "blur":
        from torchvision.transforms.functional import gaussian_blur

        sig = level * h / 224
        k = 2 * int(np.ceil(3 * sig)) + 1
        x = gaussian_blur(x, [k, k], [sig, sig])
    elif kind == "contrast":
        m = x.mean(dim=(2, 3), keepdim=True)
        x = (x - m) * level + m
    elif kind == "gamma":
        x = x.clamp(0, 1).pow(level)
    elif kind == "jpeg":
        from torchvision.io import decode_jpeg, encode_jpeg

        u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
        x = torch.stack([decode_jpeg(encode_jpeg(im, quality=int(level))) for im in u8]).float().div(255).to(x.device)
    elif kind == "lowres":
        small = F.interpolate(x, scale_factor=level, mode="bilinear", align_corners=False, antialias=True)
        x = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    elif kind == "rotate":
        sign = torch.where(torch.rand(b, generator=gen) < 0.5, -1.0, 1.0)
        ang = (sign * level * np.pi / 180).to(x.device)
        theta = torch.zeros(b, 2, 3, device=x.device)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = ang.cos(), -ang.sin(), ang.sin(), ang.cos()
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    elif kind != "clean":
        raise ValueError(kind)
    return x.clamp(0, 1)


def conditions() -> list[tuple[str, str, float]]:
    out = [("clean", "clean", 0.0)]
    for k, lv in CORRUPTIONS.items():
        for s, v in enumerate(lv, 1):
            out.append((f"{k}_{s}", k, v))
    return out


@torch.no_grad()
def job_robust(a, data, device):
    hp = tuned_params(a)
    size_t = int(hp["img_size"])
    pref_t, pos_t = tuned_cache(a, data, size_t)
    rows = robust_rows(a, data)
    rdir = Path(a.out) / "robust"
    rdir.mkdir(parents=True, exist_ok=True)
    np.save(rdir / "rows.npy", rows)
    models = [("stage_a", run_dirs(a, "stage_a"), a.img_size, Path(data["nih_cache"]), rows),
              (f"tuned{size_t}", run_dirs(a, "tuned"), size_t, pref_t, pos_t[rows])]
    amp = device.type == "cuda"
    for mname, dirs, size, pref, crow in models:
        mm, _, _ = open_cache(pref)
        for d in dirs:
            seed = int(d.name.rsplit("_s", 1)[1])
            f = rdir / f"{mname}_s{seed}.npz"
            if f.exists():
                continue
            t = time.time()
            model = load_clf(d / "best_state.pt", ENC, size, device).to(memory_format=torch.channels_last)
            res = {}
            for cname, kind, lv in conditions():
                gen = torch.Generator().manual_seed(1234)
                outs = []
                for k in range(0, len(crow), a.robust_batch):
                    xb = torch.from_numpy(np.stack([np.array(mm[r]) for r in crow[k:k + a.robust_batch]]))[:, None].to(device)
                    x = corrupt(xb.float().div(255), kind, lv, gen)
                    x = ((x.expand(-1, 3, -1, -1) - _MEAN.to(device)) / _STD.to(device)).contiguous(memory_format=torch.channels_last)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                        outs.append(model(x).float().cpu())
                res[cname] = torch.cat(outs).numpy().astype(np.float16)
            np.savez_compressed(f, rows=rows, **res)
            log(f"robust: {mname} s{seed}: {len(res)} conditions x {len(crow)} images ({(time.time() - t) / 60:.1f} min)")
            del model
            torch.cuda.empty_cache() if amp else None


JOBS = {"xai": job_xai, "fusion": job_fusion, "robust": job_robust}


def run_worker(a, data, device):
    out = Path(a.out)
    order = a.job_order.split(",")
    for job in order:
        if not roe.claim(out, f"fin_{job}"):
            continue
        t = time.time()
        log(f"job {job} started")
        try:
            if job.startswith("r224_s"):
                job_r224(a, data, device, int(job.split("_s")[1]))
            else:
                JOBS[job](a, data, device)
            log(f"job {job} done ({(time.time() - t) / 60:.1f} min)")
        except Exception as e:
            log(f"job {job} FAILED {e!r}")
            traceback.print_exc()
            (out / "errors").mkdir(exist_ok=True)
            (out / "errors" / f"{job}.txt").write_text(traceback.format_exc())


# ------------------------------------------------------------------------------------------- parent analyses
def headline(a, out: Path) -> dict:
    """nb02's re-analysis with the tuned model added as an encoder ('convnext_tiny-tunedNNN')."""
    comb = Path(a.cache_dir) / "headline_src"
    if comb.exists():
        shutil.rmtree(comb)
    (comb / "runs").mkdir(parents=True)
    src = Path(a.src)
    for d in (src / "runs").glob("*_s*"):
        (comb / "runs" / d.name).symlink_to(d.resolve())
    size_t = int(tuned_params(a)["img_size"])
    for d in run_dirs(a, "tuned"):
        (comb / "runs" / f"{ENC}-tuned{size_t}_s{d.name.rsplit('_s', 1)[1]}").symlink_to(d.resolve())
    (comb / "manifests").symlink_to((out / "manifests").resolve())
    for name in ("tables", "figures"):
        if (src / name).exists():
            (comb / name).symlink_to((src / name).resolve())
    if (src / "summary.json").exists():
        (comb / "summary.json").symlink_to((src / "summary.json").resolve())
    reanalyze.main(["--src", str(comb), "--out", str(out / "headline"), "--n-boot", str(a.n_boot)])
    s = json.loads((out / "headline" / "summary.json").read_text())
    return {"best_encoder": s.get("best_encoder"), "calibration_best": s.get("calibration_best"),
            "encoder_table": s.get("encoder_table")}


def thresholds_and_loss(p_val, y_val, p, y):
    thr = np.array([youden_threshold(y_val[:, j], p_val[:, j]) for j in range(y.shape[1])])
    loss = ((p >= thr) != (y == 1)).mean(1)
    return thr, loss


def conformal_v2(a, nih: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Selective risk control under two calibration designs, plus a val-vs-test shift diagnostic.

    within_test: patient-wise halves of the NIH test list; calibrate on one half, evaluate on the other.
        Calibration and evaluation cases are exchangeable, so the guarantee should hold (violation <= delta).
    val_to_test: calibrate on NIH validation patients, evaluate on the official test list (as notebook 05).
        Those are not exchangeable (different patients, prevalence and follow-up mix), so the guarantee need
        not hold; the diagnostic table says how far the two differ.
    Thresholds per finding (Youden) always come from validation; the loss is the per-case mean finding error.
    """
    rows, diag = [], []
    size_t = int(tuned_params(a)["img_size"])
    pid_all = nih["patient_id"].to_numpy()
    for mname, dirs in (("stage_a", run_dirs(a, "stage_a")), (f"tuned{size_t}", run_dirs(a, "tuned"))):
        if not dirs:
            continue
        z0 = np.load(dirs[0] / "preds.npz")
        pv, pt = ens(dirs, "val"), ens(dirs, "test")
        yv, yt = z0["val_y"].astype(int), z0["test_y"].astype(int)
        pid_v, pid_t = pid_all[z0["val_rows"]], pid_all[z0["test_rows"]]
        thr = np.array([youden_threshold(yv[:, j], pv[:, j]) for j in range(yv.shape[1])])
        s_v, l_v = case_margin(pv, thr), ((pv >= thr) != (yv == 1)).mean(1)
        s_t, l_t = case_margin(pt, thr), ((pt >= thr) != (yt == 1)).mean(1)
        r_full = float(l_t.mean())
        diag.append({"model": mname, "val_cases": len(l_v), "test_cases": len(l_t),
                     "val_risk_full": float(l_v.mean()), "test_risk_full": r_full,
                     "val_mean_positive_findings": float(yv.sum(1).mean()), "test_mean_positive_findings": float(yt.sum(1).mean()),
                     "val_frac_any_finding": float((yv.sum(1) > 0).mean()), "test_frac_any_finding": float((yt.sum(1) > 0).mean()),
                     "val_median_margin": float(np.median(s_v)), "test_median_margin": float(np.median(s_t)),
                     "val_risk_top50pct_margin": float(l_v[s_v >= np.median(s_v)].mean()),
                     "test_risk_top50pct_margin": float(l_t[s_t >= np.median(s_t)].mean())})
        alphas = [round(r_full - d, 4) for d in a.alpha_offsets]
        uniq_t, uniq_v = np.unique(pid_t), np.unique(pid_v)
        res = {(dz, al): [] for dz in ("within_test", "val_to_test") for al in alphas}
        for rep in range(a.n_splits):
            rng = np.random.default_rng(1000 + rep)
            sel_t = set(rng.choice(uniq_t, len(uniq_t) // 2, replace=False))
            cal_t = np.array([u in sel_t for u in pid_t])
            sel_v = set(rng.choice(uniq_v, len(uniq_v) // 2, replace=False))
            cal_v = np.array([u in sel_v for u in pid_v])
            for al in alphas:
                c = calibrate_selective(s_t[cal_t], l_t[cal_t], al, delta=a.delta)
                e = evaluate_selective(s_t[~cal_t], l_t[~cal_t], c["lambda"])
                res[("within_test", al)].append({**e, "cal_cov": c["certified_coverage_cal"]})
                c = calibrate_selective(s_v[cal_v], l_v[cal_v], al, delta=a.delta)
                e = evaluate_selective(s_t, l_t, c["lambda"])
                res[("val_to_test", al)].append({**e, "cal_cov": c["certified_coverage_cal"]})
        for (dz, al), lst in res.items():
            df = pd.DataFrame(lst)
            ok = df.coverage > 0
            rows.append({"model": mname, "design": dz, "alpha": al, "alpha_offset_from_test_risk": round(r_full - al, 4),
                         "delta": a.delta, "n_splits": len(df), "test_risk_full_coverage": r_full,
                         "frac_splits_certified": float(ok.mean()),
                         "eval_coverage_mean": float(df.coverage.mean()), "eval_coverage_p05": float(df.coverage.quantile(0.05)),
                         "eval_risk_accepted_mean": float(df.risk_accepted[ok].mean()) if ok.any() else np.nan,
                         "violation_rate": float((df.risk_accepted[ok] > al).mean()) if ok.any() else np.nan,
                         "violation_rate_all_splits": float(((df.risk_accepted > al) & ok).mean())})
        log(f"conformal_v2: {mname} done")
    t, dg = pd.DataFrame(rows), pd.DataFrame(diag)
    t.to_csv(out / "tables" / "T20_conformal_designs.csv", index=False)
    dg.to_csv(out / "tables" / "T20b_val_test_shift.csv", index=False)
    return t, dg


def conformal(a, data, out: Path) -> pd.DataFrame:
    nih = data["nih"]
    rows = []
    size_t = int(tuned_params(a)["img_size"])
    for mname, dirs in (("stage_a", run_dirs(a, "stage_a")), (f"tuned{size_t}", run_dirs(a, "tuned"))):
        if not dirs:
            continue
        z0 = np.load(dirs[0] / "preds.npz")
        pv, pt = ens(dirs, "val"), ens(dirs, "test")
        yv, yt = z0["val_y"].astype(int), z0["test_y"].astype(int)
        pid_v = nih["patient_id"].to_numpy()[z0["val_rows"]]
        uniq = np.unique(pid_v)
        # full-coverage risk from a reference split, to place the alpha grid
        _, l_full = thresholds_and_loss(pv, yv, pt, yt)
        r_full = float(l_full.mean())
        alphas = [round(r_full - d, 4) for d in a.alpha_offsets]
        res = {al: [] for al in alphas}
        for rep in range(a.n_splits):
            rng = np.random.default_rng(1000 + rep)
            sel = set(rng.choice(uniq, len(uniq) // 2, replace=False))
            in_a = np.array([u in sel for u in pid_v])
            thr = np.array([youden_threshold(yv[in_a, j], pv[in_a, j]) for j in range(yv.shape[1])])
            s_cal = case_margin(pv[~in_a], thr)
            l_cal = ((pv[~in_a] >= thr) != (yv[~in_a] == 1)).mean(1)
            s_t = case_margin(pt, thr)
            l_t = ((pt >= thr) != (yt == 1)).mean(1)
            for al in alphas:
                c = calibrate_selective(s_cal, l_cal, al, delta=a.delta)
                e = evaluate_selective(s_t, l_t, c["lambda"])
                res[al].append({**e, "cal_cov": c["certified_coverage_cal"]})
        for al in alphas:
            df = pd.DataFrame(res[al])
            ok = df.coverage > 0
            rows.append({"model": mname, "alpha": al, "delta": a.delta, "n_splits": len(df), "test_risk_full_coverage": r_full,
                         "frac_splits_certified": float(ok.mean()),
                         "test_coverage_mean": float(df.coverage.mean()), "test_coverage_p05": float(df.coverage.quantile(0.05)),
                         "test_risk_accepted_mean": float(df.risk_accepted[ok].mean()) if ok.any() else np.nan,
                         "violation_rate": float((df.risk_accepted[ok] > al).mean()) if ok.any() else np.nan})
        log(f"conformal: {mname} done ({len(alphas)} alphas x {a.n_splits} splits)")
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T20_conformal_deferral.csv", index=False)
    return t


def iu_deferral(a, data, out: Path) -> pd.DataFrame:
    rows = []
    size_t = int(tuned_params(a)["img_size"])
    for mname, dirs in (("stage_a", run_dirs(a, "stage_a")), (f"tuned{size_t}", run_dirs(a, "tuned"))):
        if not dirs:
            continue
        z0 = np.load(dirs[0] / "preds.npz")
        pv, pt, pi = ens(dirs, "val"), ens(dirs, "test"), ens(dirs, "iu")
        yv, yt, yi = z0["val_y"].astype(int), z0["test_y"].astype(int), z0["iu_y"].astype(int)
        names = list(z0["iu_label_names"])
        thr = np.array([youden_threshold(yv[:, j], pv[:, j]) for j in range(yv.shape[1])])
        delta = delta_for_target(pv, thr, a.target_deferral)
        tg = [t for t in IU_FROM_NIH if t in names and 20 <= yi[:, names.index(t)].sum() <= len(yi) - 20]
        if not tg:
            log(f"iu_deferral: {mname}: no IU label with >= 20 positives and negatives; skipped")
            continue

        def mapped(p, y, iu: bool):
            r = recentre(p, thr)
            cols, ys = [], []
            for t in tg:
                srcs = [NIH_LABELS.index(s) for s in IU_FROM_NIH[t]]
                cols.append(r[:, srcs].max(1))
                ys.append(yi[:, names.index(t)] if iu else y[:, srcs].max(1))
            return np.stack(cols, 1), np.stack(ys, 1)

        for split, p, y, iu in (("NIH test", pt, yt, False), ("IU external", pi, yi, True)):
            defer = case_margin(p, thr) < delta
            r, ym = mapped(p, y, iu)
            acc = ((r >= 0.5) == (ym == 1)).mean(1)
            rows.append({"model": mname, "set": split, "n_cases": int(len(p)), "mapped_labels": "; ".join(tg),
                         "deferral_rate": float(defer.mean()), "target_val_deferral": a.target_deferral,
                         "accuracy_all": float(acc.mean()), "accuracy_accepted": float(acc[~defer].mean()) if (~defer).any() else np.nan,
                         "accuracy_deferred": float(acc[defer].mean()) if defer.any() else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T21_iu_deferral.csv", index=False)
    return t


# ------------------------------------------------------------------------------------------- final tables
def ece_macro(y, p):
    return float(np.mean([expected_calibration_error(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def t16_resolution(a, data, out: Path) -> pd.DataFrame:
    nih = data["nih"]
    sets = {"stage_a (default HP, 224 px)": run_dirs(a, "stage_a"), "tuned HP, 224 px": run_dirs(a, "r224"),
            f"tuned HP, {int(tuned_params(a)['img_size'])} px": run_dirs(a, "tuned")}
    sets = {k: v for k, v in sets.items() if v}
    if len(sets) < 2:
        return pd.DataFrame()
    z0 = np.load(next(iter(sets.values()))[0] / "preds.npz")
    y = z0["test_y"].astype(int)
    pid = nih["patient_id"].to_numpy()[z0["test_rows"]]
    names = list(z0["iu_label_names"])
    P = {k: ens(v, "test") for k, v in sets.items()}
    rows = []
    keys = list(sets)
    for k in keys:
        rows.append({"model": k, "n_seeds": len(sets[k]), "test_macro_auroc": macro_auc(y, P[k]),
                     "iu_macro_auroc": hpo.iu_macro(ens(sets[k], "iu"), z0["iu_y"], names), "test_macro_ece": ece_macro(y, P[k]),
                     "comparison": None})
    pairs = [(keys[i], keys[j]) for i in range(len(keys)) for j in range(i) ]
    for ka, kb in pairs:
        d = paired_macro_auc_diff(y, P[ka], P[kb], pid, n_boot=a.n_boot, seed=17)
        rows.append({"model": None, "comparison": f"{ka} minus {kb}", "diff": d["diff"], "diff_ci95_low": d["diff_ci95_low"],
                     "diff_ci95_high": d["diff_ci95_high"], "p_boot": d["p_boot"]})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T16_resolution_ablation.csv", index=False)
    return t


def t17_saliency(a, out: Path) -> pd.DataFrame:
    from scipy.stats import wilcoxon

    xdir = out / "xai_methods"
    rows, pv = [], {}
    pgs = {}
    for f in sorted(xdir.glob("pointing_*.csv")):
        model, meth = f.stem[len("pointing_"):].rsplit("_", 1)
        pg = pd.read_csv(f)
        occ_f = xdir / f"occlusion_{model}_{meth}.csv"
        occ = pd.read_csv(occ_f) if occ_f.exists() and occ_f.stat().st_size > 2 else pd.DataFrame()
        pgs[(model, meth)] = pg
        lo, hi = cluster_boot_mean(pg.hit.to_numpy(float), pg.image_id.to_numpy(), n_boot=a.n_boot)
        r = {"model": model, "method": meth, "n_boxes": len(pg), "hit_rate": pg.hit.mean(), "hit_ci95_low": lo, "hit_ci95_high": hi,
             "chance": pg.chance_hit.mean(), "n_occlusion": len(occ)}
        if len(occ):
            ds, dr = occ.drop_salient.to_numpy(), occ.drop_moved_mask.to_numpy()
            r |= {"occl_drop_salient": ds.mean(), "occl_drop_moved": dr.mean(), "occl_frac_salient_gt_moved": (ds > dr).mean(),
                  "occl_wilcoxon_p": float(wilcoxon(ds, dr).pvalue) if (ds != dr).any() else 1.0}
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        for (model, meth), pg in pgs.items():
            if meth != "gradcam" and (model, "gradcam") in pgs:
                m = pg.merge(pgs[(model, "gradcam")][["box_id", "hit"]], on="box_id", suffixes=("", "_ref"))
                pv[f"{model}|{meth}"] = mcnemar_exact(m.hit.to_numpy(), m.hit_ref.to_numpy())
        rej = holm_bonferroni(pv) if pv else {}
        t["mcnemar_p_vs_gradcam"] = [pv.get(f"{m}|{k}") for m, k in zip(t.model, t.method)]
        t["holm_significant_vs_gradcam"] = [rej.get(f"{m}|{k}") for m, k in zip(t.model, t.method)]
        t.to_csv(out / "tables" / "T17_saliency_methods.csv", index=False)
    return t


def t18_fusion(a, data, out: Path) -> pd.DataFrame:
    nih = data["nih"]
    fdir = out / "fusion_ctrl"
    test = np.where(nih["split"].to_numpy() == "test")[0]
    y = roe.nih_label_matrix(nih["raw_labels"]).astype(int)[test]
    pid = nih["patient_id"].to_numpy()[test]
    names = ["image_only", "cross_attn_meta", "cross_attn_meta_masked"]
    P = {}
    for n in names:
        fs = sorted(fdir.glob(f"{n}_s*.npz"))
        if fs:
            P[n] = np.mean([sigmoid(np.load(f)["test_logits"].astype(np.float32)) for f in fs], 0)
    if len(P) < 3:
        return pd.DataFrame()
    rows = [{"config": n, "test_macro_auroc": macro_auc(y, P[n])} for n in names]
    comps = [("cross_attn_meta", "cross_attn_meta_masked", "metadata at matched capacity"),
             ("cross_attn_meta_masked", "image_only", "head capacity without metadata"),
             ("cross_attn_meta", "image_only", "total (as in nb03)")]
    pv = {}
    for ka, kb, what in comps:
        d = paired_macro_auc_diff(y, P[ka], P[kb], pid, n_boot=a.n_boot, seed=23)
        pv[what] = d["p_boot"]
        rows.append({"config": f"{ka} minus {kb}", "effect": what, "diff": d["diff"], "diff_ci95_low": d["diff_ci95_low"],
                     "diff_ci95_high": d["diff_ci95_high"], "p_boot": d["p_boot"]})
    rej = holm_bonferroni(pv)
    t = pd.DataFrame(rows)
    t["holm_significant"] = t.get("effect", pd.Series([None] * len(t))).map(lambda e: rej.get(e) if isinstance(e, str) else None)
    t.to_csv(out / "tables" / "T18_fusion_capacity_control.csv", index=False)
    return t


def t19_robust(a, data, out: Path) -> pd.DataFrame:
    nih = data["nih"]
    rdir = out / "robust"
    if not (rdir / "rows.npy").exists():
        return pd.DataFrame()
    rows_r = np.load(rdir / "rows.npy")
    yall = roe.nih_label_matrix(nih["raw_labels"]).astype(int)
    y = yall[rows_r]
    pid = nih["patient_id"].to_numpy()[rows_r]
    size_t = int(tuned_params(a)["img_size"])
    out_rows = []
    for mname, dirs in (("stage_a", run_dirs(a, "stage_a")), (f"tuned{size_t}", run_dirs(a, "tuned"))):
        fs = sorted(rdir.glob(f"{mname}_s*.npz"))
        if not fs or not dirs:
            continue
        z0 = np.load(dirs[0] / "preds.npz")
        pv, yv = ens(dirs, "val"), z0["val_y"].astype(int)
        thr = np.array([youden_threshold(yv[:, j], pv[:, j]) for j in range(yv.shape[1])])
        delta = delta_for_target(pv, thr, a.target_deferral)
        from scipy.optimize import minimize_scalar

        zv = np.log(pv + 1e-7) - np.log(1 - pv + 1e-7)

        def nll(t, z, yy):
            q = sigmoid(z / t)
            return -np.mean(yy * np.log(q + 1e-9) + (1 - yy) * np.log(1 - q + 1e-9))

        temps = np.array([minimize_scalar(nll, bounds=(0.05, 20), args=(zv[:, j], yv[:, j]), method="bounded").x for j in range(yv.shape[1])])
        Z = [np.load(f) for f in fs]
        conds = [c for c in Z[0].files if c != "rows"]
        P = {c: np.mean([sigmoid(z[c].astype(np.float32)) for z in Z], 0) for c in conds}
        for c in conds:
            p = P[c]
            zc = np.log(p + 1e-7) - np.log(1 - p + 1e-7)
            defer = case_margin(p, thr) < delta
            acc = ((p >= thr) == (y == 1)).mean(1)
            r = {"model": mname, "condition": c, "n_images": int(len(p)), "n_seeds": len(Z), "macro_auroc": macro_auc(y, p),
                 "macro_ece_temp_scaled": ece_macro(y, sigmoid(zc / temps)), "deferral_rate": float(defer.mean()),
                 "accuracy_all": float(acc.mean()), "accuracy_accepted": float(acc[~defer].mean()) if (~defer).any() else np.nan}
            if c != "clean":
                d = paired_macro_auc_diff(y, p, P["clean"], pid, n_boot=min(a.n_boot, 500), seed=31)
                r |= {"auroc_drop_vs_clean": d["diff"], "drop_ci95_low": d["diff_ci95_low"], "drop_ci95_high": d["diff_ci95_high"]}
            out_rows.append(r)
    t = pd.DataFrame(out_rows)
    if len(t):
        t.to_csv(out / "tables" / "T19_robustness_shift.csv", index=False)
    return t


# ------------------------------------------------------------------------------------------- figures
def pretty_model(m: str) -> str:
    base = {"convnext_tiny": "ConvNeXt-T", "densenet121": "DenseNet-121", "vit_base": "ViT-B", "dinov2_vitb14": "DINOv2 ViT-B",
            "resnet50": "ResNet-50", "swin_tiny": "Swin-T"}
    if "-tuned" in m:
        b, s = m.split("-tuned")
        return f"{base.get(b, b)} tuned ({s} px)"
    return base.get(m, m)


def figures(out: Path, t17: pd.DataFrame, t19: pd.DataFrame, t20: pd.DataFrame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    colors = {"gradcam": "#4C72B0", "gradcampp": "#DD8452", "ig": "#55A868", "rollout": "#8172B3"}
    nice = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "ig": "Integrated Gradients", "rollout": "Attention rollout"}
    if len(t17):
        rank = {m: k for k, m in enumerate(XAI_ENCODERS)}
        models = sorted(dict.fromkeys(t17.model), key=lambda m: ("-tuned" in m, rank.get(m.split("-tuned")[0], 99)))
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.45})
        meths = [m for m in nice if m in set(t17.method)]
        w = 0.8 / len(meths)
        for k, m in enumerate(meths):
            sub = t17[t17.method == m].set_index("model").reindex(models)
            x = np.arange(len(models)) + (k - (len(meths) - 1) / 2) * w
            axes[0].errorbar(x, sub.hit_rate, yerr=[(sub.hit_rate - sub.hit_ci95_low).clip(lower=0),
                                                     (sub.hit_ci95_high - sub.hit_rate).clip(lower=0)], fmt="o", ms=3,
                             lw=0.8, capsize=1.5, color=colors[m], label=nice[m])
            if "occl_frac_salient_gt_moved" in sub:
                axes[1].bar(x, sub.occl_frac_salient_gt_moved, w, color=colors[m], label=nice[m])
        ch = t17.groupby("model").chance.mean().reindex(models)
        axes[0].scatter(np.arange(len(models)), ch, marker="_", s=150, color="#8C8C8C", zorder=3, label="chance")
        for ax, yl, tt in ((axes[0], "Pointing-game hit rate", "Map maximum inside expert box"),
                           (axes[1], "Share of images: salient mask > moved mask", "Occlusion faithfulness")):
            ax.set_xticks(range(len(models)), [pretty_model(m) for m in models], rotation=30, ha="right")
            ax.set_ylabel(yl)
            ax.set_ylim(0, 1)
            ax.set_title(tt)
        axes[1].axhline(0.5, color="black", lw=0.6, ls=":")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False)
        fig.savefig(out / "figures" / "F10_saliency_methods.png", bbox_inches="tight")
        plt.close(fig)
    if len(t19):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.35})
        kinds = list(CORRUPTIONS)
        for k, (mname, sub) in enumerate(t19.groupby("model", sort=False)):
            sub = sub.set_index("condition")
            for s, mk in ((1, "o"), (2, "s")):
                cs = [f"{c}_{s}" for c in kinds]
                x = np.arange(len(kinds)) + (k - 0.5) * 0.3
                axes[0].scatter(x, sub.reindex(cs).auroc_drop_vs_clean, marker=mk, s=14, color=["#4C72B0", "#DD8452"][k],
                                label=f"{mname}, severity {s}")
                axes[1].scatter(x, sub.reindex(cs).deferral_rate, marker=mk, s=14, color=["#4C72B0", "#DD8452"][k])
            axes[1].axhline(sub.loc["clean", "deferral_rate"], color=["#4C72B0", "#DD8452"][k], lw=0.6, ls=":")
        axes[0].axhline(0, color="black", lw=0.6, ls=":")
        for ax, yl, tt in ((axes[0], "Macro-AUROC change vs clean", "Discrimination under corruption"),
                           (axes[1], "Share of cases deferred", "QA deferral under corruption")):
            ax.set_xticks(range(len(kinds)), kinds, rotation=30, ha="right")
            ax.set_ylabel(yl)
            ax.set_title(tt)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False)
        fig.savefig(out / "figures" / "F11_robustness.png", bbox_inches="tight")
        plt.close(fig)
    if len(t20):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.35})
        for k, (mname, sub) in enumerate(t20.groupby("model", sort=False)):
            c = ["#4C72B0", "#DD8452"][k % 2]
            axes[0].plot(sub.alpha, sub.test_risk_accepted_mean, "o-", ms=3, lw=1, color=c, label=mname)
            axes[1].plot(sub.alpha, sub.test_coverage_mean, "o-", ms=3, lw=1, color=c)
        lo, hi = t20.alpha.min(), t20.alpha.max()
        axes[0].plot([lo, hi], [lo, hi], color="black", lw=0.6, ls=":", label="risk = target")
        axes[0].set_xlabel("Target risk of accepted cases")
        axes[0].set_ylabel("Realised test risk (accepted)")
        axes[0].set_title("Realised risk vs target")
        axes[1].set_xlabel("Target risk of accepted cases")
        axes[1].set_ylabel("Test coverage (share accepted)")
        axes[1].set_title("Share of cases accepted")
        axes[1].set_ylim(0, 1)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)
        fig.savefig(out / "figures" / "F12_conformal_deferral.png", bbox_inches="tight")
        plt.close(fig)


# ------------------------------------------------------------------------------------------- main
def spawn(a, argv, n_gpu: int) -> list[int]:
    jobs = [f"r224_s{s}" for s in a.seeds]
    orders = [["xai", "fusion", "robust"] + jobs, jobs + ["robust", "fusion", "xai"]]
    if a.skip_train:
        orders = [[j for j in o if not j.startswith("r224")] for o in orders]
    procs = []
    base = list(argv) if argv is not None else sys.argv[1:]
    for k in range(max(1, n_gpu)):
        env = dict(os.environ)
        if n_gpu > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(k)
        cmd = [sys.executable, str(Path(__file__).resolve()), *base, "--phase", "worker", "--worker-id", str(k),
               "--t0", repr(T0), "--job-order", ",".join(orders[k % 2])]
        procs.append(subprocess.Popen(cmd, env=env))
    return procs


def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="nb01 results (Stage-A weights, predictions, manifests)")
    ap.add_argument("--tuned", required=True, help="nb04 results (runs_tuned, summary_hpo.json)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--final-epochs", type=int, default=5)
    ap.add_argument("--final-patience", type=int, default=2)
    ap.add_argument("--time-budget-h", type=float, default=11.0)
    ap.add_argument("--epoch-s-224", type=float, default=1300.0)
    ap.add_argument("--pos-weight-cap", type=float, default=30.0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--xai-seed", type=int, default=13)
    ap.add_argument("--n-occlusion", type=int, default=400)
    ap.add_argument("--max-boxes", type=int, default=None, help="smoke tests only")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--head-patience", type=int, default=4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--head-batch", type=int, default=1024)
    ap.add_argument("--robust-n", type=int, default=10000)
    ap.add_argument("--robust-batch", type=int, default=128)
    ap.add_argument("--target-deferral", type=float, default=0.2)
    ap.add_argument("--alpha-offsets", nargs="+", type=float, default=[0.005, 0.01, 0.02, 0.03, 0.05])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help=argparse.SUPPRESS)  # prepare_data compatibility
    ap.add_argument("--skip-train", action="store_true", help="skip the r224 retraining (smoke tests)")
    ap.add_argument("--skip-headline", action="store_true")
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--job-order", default="xai,fusion,robust", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.t0 is not None:
        T0 = a.t0
    if a.worker_id is not None:
        WORKER = f"[gpu {a.worker_id}]"
    out, src = Path(a.out), Path(a.src)
    for d in ("tables", "figures", "manifests"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if a.phase is None:
        for f in (src / "manifests").glob("*_manifest.*"):
            if not (out / "manifests" / f.name).exists():
                shutil.copy2(f, out / "manifests" / f.name)
            relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = roe.prepare_data(a)
    if a.phase == "worker":
        run_worker(a, data, device)
        return

    log("device", device, "gpus", torch.cuda.device_count(), "| tuned params", tuned_params(a))
    n_gpu = torch.cuda.device_count()
    procs = spawn(a, argv, n_gpu) if n_gpu > 0 else []
    if not procs:  # CPU: run the jobs in this process
        a.job_order = ",".join(["xai", "fusion", "robust"] + ([] if a.skip_train else [f"r224_s{s}" for s in a.seeds]))
        run_worker(a, data, device)
    summary = {"tuned_params": tuned_params(a), "errors": {}}
    for name, fn in (("conformal", lambda: conformal(a, data, out)), ("iu_deferral", lambda: iu_deferral(a, data, out)),
                     ("headline", (lambda: headline(a, out)) if not a.skip_headline else None)):
        if fn is None:
            continue
        try:
            r = fn()
            summary[name] = r.round(4).to_dict("records") if isinstance(r, pd.DataFrame) else r
        except Exception as e:
            log(f"{name} FAILED {e!r}")
            traceback.print_exc()
            summary["errors"][name] = repr(e)
    codes = [p.wait() for p in procs]
    summary["worker_exit_codes"] = codes
    tabs = {}
    for name, fn in (("T16", lambda: t16_resolution(a, data, out)), ("T17", lambda: t17_saliency(a, out)),
                     ("T18", lambda: t18_fusion(a, data, out)), ("T19", lambda: t19_robust(a, data, out))):
        try:
            tabs[name] = fn()
            summary[name] = tabs[name].round(4).to_dict("records")
        except Exception as e:
            log(f"{name} FAILED {e!r}")
            traceback.print_exc()
            summary["errors"][name] = repr(e)
            tabs[name] = pd.DataFrame()
    try:
        t20 = pd.read_csv(out / "tables" / "T20_conformal_deferral.csv") if (out / "tables" / "T20_conformal_deferral.csv").exists() else pd.DataFrame()
        figures(out, tabs["T17"], tabs["T19"], t20)
    except Exception as e:
        log(f"figures FAILED {e!r}")
        traceback.print_exc()
        summary["errors"]["figures"] = repr(e)
    if (out / "errors").exists():
        summary["job_errors"] = {f.stem: f.read_text()[-600:] for f in (out / "errors").glob("*.txt")}
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_finalize.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
