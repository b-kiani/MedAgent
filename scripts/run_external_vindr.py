#!/usr/bin/env python
"""Notebook 09: external test on VinDr-CXR (Kaggle VinBigData competition DICOMs; GPU T4 x2, internet on).

    python scripts/run_external_vindr.py --src <nb01>/results --tuned <nb04>/results --finalized <nb05>/results \
        --out /kaggle/working/results

Nothing is trained or tuned on VinDr: every threshold, temperature and deferral rule comes from NIH validation.
The 15,000 labelled competition images (train/, two Vietnamese hospitals, each read by 3 of 17 radiologists, with
boxes) are the test set. Nine VinDr findings have an NIH counterpart (data/vindr.py: VINDR_FROM_NIH); the reference
standard is the majority of the three readers, with "any reader" and "all three" as sensitivity analyses.

GPU workers (claim jobs; one process per GPU)
  sup      every saved supervised model (Stage A: 6 encoders x 3 seeds; tuned ConvNeXt-T at 320 and 224 px) on VinDr
  xai      pointing game on the readers' boxes: Grad-CAM, Integrated Gradients (+ attention rollout for ViTs),
           the same models and seed as notebook 05's NIH comparison (T17)
  fmnih_*  frozen-encoder probes (notebook 07's protocol, 100% of NIH training patients, L-BFGS) refitted on NIH
  fmvd_*   the same probes applied to VinDr. RAD-DINO's pretraining saw the NIH images, not VinDr, so VinDr tests
           whether its NIH lead is real.
Parent (CPU): decodes the DICOMs into uint8 caches while the GPUs fit the NIH probes, then the tables.

Tables (results/tables)
  T28a  AUROC per finding: VinDr (majority) and NIH test on the same mapped findings; "any abnormality" row
  T28b  macro AUROC with bootstrap CIs, three reference standards, every model
  T28c  paired macro-AUROC differences on VinDr and NIH test (Holm over the VinDr comparisons)
  T28d  radiologists vs model, leave-one-reader-out (each reader against the agreement of the other two);
        T28d_radiologists (each of the 17 readers), T28d_curves (model ROC under the same reference)
  T28e  calibration: ECE and mean predicted vs observed prevalence, raw and NIH-val temperature-scaled
  T28f  subgroups from the DICOM headers (sex, age band, manufacturer)
  T29a  deferral guarantee calibrated on NIH validation, deployed on NIH test vs VinDr
  T29b  labelled VinDr images needed to restore it; T29c label-shift reweighting (BBSE, oracle); T29d accepted vs
        deferred accuracy at the NIH-chosen 20% deferral; T29e deferral scores (AURC) on VinDr
  T30   pointing game on VinDr vs NIH (T17); T30b per finding
Figures F17 external AUROC, F18 readers vs model, F19 deferral transfer, F20 pointing game.

Data use: competition rules allow non-commercial research and forbid redistribution, so decoded images, per-image
labels and per-image predictions stay in the scratch cache; only aggregate tables and figures are written to --out.
Research code; not for clinical use.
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
import run_extras as rx  # noqa: E402
import run_finalize as fin  # noqa: E402
import run_fm_benchmark as fmb  # noqa: E402
import run_open_experiments as roe  # noqa: E402
from medagent_fm.agents.conformal import calibrate_selective, evaluate_selective  # noqa: E402
from medagent_fm.agents.evaluate import case_margin, delta_for_target, recentre  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data import vindr as vd  # noqa: E402
from medagent_fm.data.cache import box_to_input_frame, gpu_prep, open_cache  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import NIH_LABELS, nih_label_matrix, sigmoid, style, youden_threshold  # noqa: E402
from medagent_fm.eval.metrics import (WeightedAUC, expected_calibration_error, holm_bonferroni,  # noqa: E402
                                      paired_macro_auc_diff, patient_boot_weights)
from medagent_fm.models.classifier import cam_target_layer  # noqa: E402
from medagent_fm.xai.benchmark import cluster_boot_mean, mcnemar_exact  # noqa: E402
from medagent_fm.xai.methods import make_method  # noqa: E402

T0 = time.time()
WORKER = ""
ENC = "convnext_tiny"
STAGE_A = ["convnext_tiny", "densenet121", "resnet50", "swin_tiny", "vit_base", "dinov2_vitb14"]
FM_ORDER = ["rad_dino", "imagenet_convnext_tiny", "biomedclip", "dinov2_vitb14", "xrv_chex", "xrv_mimic", "clip_vitb16"]
XAI_ENCODERS = ["convnext_tiny", "densenet121", "vit_base", "dinov2_vitb14"]
VIT = ("vit_base", "dinov2_vitb14")
NAMES = list(vd.VINDR_FROM_NIH)


def log(*m):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *m, flush=True)


# ============================================================================== paths and caches
def cdir(a) -> Path:
    d = Path(a.cache_dir) / "vindr"
    d.mkdir(parents=True, exist_ok=True)
    return d


def pred_dir(a) -> Path:
    d = cdir(a) / "preds"
    d.mkdir(parents=True, exist_ok=True)
    return d


def vprefix(a, size: int) -> Path:
    return cdir(a) / f"vindr_{size}"


def vindr_ready(a, size: int) -> bool:
    return Path(str(vprefix(a, size)) + "_meta.json").exists()


def wait_vindr(a, size: int):
    t, last = time.time(), 0.0
    while not vindr_ready(a, size):
        if time.time() - t > a.wait_hours * 3600:
            raise TimeoutError(f"VinDr {size}px cache not ready after {a.wait_hours} h")
        if time.time() - last > 300:
            log(f"waiting for the VinDr {size}px cache")
            last = time.time()
        time.sleep(15)


def tuned_size(a) -> int:
    return int(fin.tuned_params(a)["img_size"])


def sup_runs(a) -> list[tuple[str, str, str, int, Path]]:
    """(group, name, encoder, size, run dir) for each saved supervised model."""
    st = tuned_size(a)
    out = []
    for enc in STAGE_A:
        for s in a.seeds:
            out.append((f"stageA_{enc}", f"stageA_{enc}_s{s}", enc, a.img_size, Path(a.src) / "runs" / f"{enc}_s{s}"))
    for s in a.seeds:
        out.append((f"tuned{st}", f"tuned{st}_s{s}", ENC, st, Path(a.tuned) / "runs_tuned" / f"{ENC}_s{s}"))
        if a.finalized and st != a.img_size:
            out.append((f"tuned{a.img_size}", f"tuned{a.img_size}_s{s}", ENC, a.img_size,
                        Path(a.finalized) / "r224" / "runs_tuned" / f"{ENC}_s{s}"))
    if a.sup_groups:
        out = [r for r in out if r[0] in a.sup_groups]
    return [r for r in out if (r[4] / "best_state.pt").exists() and (r[4] / "preds.npz").exists()]


# ============================================================================== GPU jobs
@torch.no_grad()
def predict_cache(model, mm, batch: int, device) -> np.ndarray:
    amp = device.type == "cuda"
    out = []
    for k in range(0, len(mm), batch):
        x = torch.from_numpy(np.array(mm[k:k + batch]))[:, None].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out.append(model(gpu_prep(x)).float().cpu())
    return torch.cat(out).numpy()


def job_sup(a, device):
    runs = sup_runs(a)
    for size in sorted({r[3] for r in runs}):
        wait_vindr(a, size)
    for _, name, enc, size, rd in runs:
        f = pred_dir(a) / f"{name}.npy"
        if f.exists():
            continue
        t = time.time()
        mm, _, _ = open_cache(vprefix(a, size))
        model = fin.load_clf(rd / "best_state.pt", enc, size, device)
        np.save(f, predict_cache(model, mm, a.batch, device).astype(np.float32))
        log(f"sup: {name} on {len(mm)} VinDr images ({(time.time() - t) / 60:.1f} min)")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None


def load_labels(a) -> dict:
    z = np.load(cdir(a) / "labels.npz", allow_pickle=True)
    lab = {k: z[k] for k in z.files}
    lab["boxes"] = pd.read_csv(cdir(a) / "boxes.csv")
    ok = lab["ok3"].astype(bool)
    okf = Path(str(vprefix(a, a.img_size)) + "_ok.npy")
    if okf.exists():
        ok &= np.load(okf)
    lab["ok"] = ok
    return lab


def xai_pairs(a, lab) -> list[dict]:
    """Majority-positive (image, finding) pairs with the boxes of the readers who marked it; at most N per finding."""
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
            out.append({"row": int(r), "finding": name, "boxes": g[["x", "y", "w", "h"]].to_numpy(float)})
    return out


def point_pairs(model, method, pairs: list[dict], mm, geo, size: int, device) -> list[dict]:
    rows = []
    for pr in pairs:
        r, g = pr["row"], geo[pr["row"]]
        x = gpu_prep(torch.from_numpy(np.array(mm[r]))[None, None].to(device))
        srcs = [NIH_LABELS.index(s) for s in vd.VINDR_FROM_NIH[pr["finding"]]]
        j = srcs[0]
        if len(srcs) > 1:  # Nodule/Mass: the NIH output the model itself scores higher
            with torch.no_grad():
                j = srcs[int(model(x)[0, srcs].float().argmax())]
        cam = method(x, j)[0]
        py, px = np.unravel_index(np.argmax(cam), cam.shape)
        mask = np.zeros((size, size), bool)
        hit = False
        for b in pr["boxes"]:
            x0, y0, w, h = box_to_input_frame(*b, g)
            hit |= bool((x0 <= px <= x0 + w) and (y0 <= py <= y0 + h))
            mask[max(0, int(np.floor(y0))):int(np.ceil(y0 + h)) + 1, max(0, int(np.floor(x0))):int(np.ceil(x0 + w)) + 1] = True
        _, _, _, padx, pady = g
        content = (size - 2 * padx) * (size - 2 * pady)
        rows.append({"row": r, "finding": pr["finding"], "nih_output": NIH_LABELS[j], "hit": hit,
                     "chance": float(min(1.0, mask.sum() / max(content, 1)))})
    return rows


def job_xai(a, device):
    st = tuned_size(a)
    lab = load_labels(a)
    pairs = xai_pairs(a, lab)
    specs = [(f"stageA_{e}", Path(a.src) / "runs" / f"{e}_s{a.xai_seed}", e, a.img_size) for e in XAI_ENCODERS]
    specs.append((f"tuned{st}", Path(a.tuned) / "runs_tuned" / f"{ENC}_s{a.xai_seed}", ENC, st))
    xdir = cdir(a) / "xai"
    xdir.mkdir(exist_ok=True)
    log(f"xai: {len(pairs)} (image, finding) pairs")
    for name, rd, enc, size in specs:
        if not (rd / "best_state.pt").exists():
            log(f"xai: no weights for {name}; skipped")
            continue
        wait_vindr(a, size)
        mm, geo, _ = open_cache(vprefix(a, size))
        model = fin.load_clf(rd / "best_state.pt", enc, size, device)
        layer = cam_target_layer(model)
        for meth in ["gradcam", "ig"] + (["rollout"] if enc in VIT else []):
            f = xdir / f"pointing_{name}_{meth}.csv"
            if f.exists():
                continue
            t = time.time()
            m = make_method(meth, model, enc, layer)
            try:
                rows = point_pairs(model, m, pairs, mm, geo, size, device)
            finally:
                m.remove()
            d = pd.DataFrame(rows)
            d.to_csv(f, index=False)
            log(f"xai: {name} {meth}: hit {d.hit.mean():.3f} on {len(d)} pairs ({(time.time() - t) / 60:.1f} min)")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None


def job_fmnih(a, data, device, name: str):
    f = cdir(a) / "fm" / f"{name}.npz"
    f.parent.mkdir(exist_ok=True)
    nih = data["nih"]
    split = nih["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    yall = nih_label_matrix(nih["raw_labels"]).astype(np.float32)
    t = time.time()
    fm = fmb.FM(name, device, pretrained=not a.no_pretrained)
    X = torch.as_tensor(np.asarray(fmb.extract(fm, data["nih_cache"], len(nih), a.fm_batch, device), dtype=np.float32), device=device)
    ix = {s: torch.as_tensor(v, device=device) for s, v in idx.items()}
    pred, info = fmb.train_probe(X[ix["train"]], torch.as_tensor(yall[idx["train"]], device=device), X[ix["val"]],
                                 torch.as_tensor(yall[idx["val"]], device=device), device, seed=0, solver="lbfgs")
    np.savez(f, val_p=pred(X[ix["val"]]).astype(np.float32), test_p=pred(X[ix["test"]]).astype(np.float32),
             val_rows=idx["val"], test_rows=idx["test"], weight_decay=info["weight_decay"], val_auc=info["val_auc"],
             **{f"param_{k}": v for k, v in info["params"].items()})
    log(f"fm {name}: NIH probe, val macro AUROC {info['val_auc']:.4f} ({(time.time() - t) / 60:.1f} min)")
    del X
    if vindr_ready(a, a.img_size) and roe.claim(Path(a.out), f"x9_fmvd_{name}"):
        job_fmvd(a, device, name, fm)
    del fm
    torch.cuda.empty_cache() if device.type == "cuda" else None


def job_fmvd(a, device, name: str, fm=None):
    f = cdir(a) / "fm" / f"{name}.npz"
    if not f.exists():
        raise RuntimeError(f"no NIH probe for {name} (its fmnih job failed)")
    wait_vindr(a, a.img_size)
    t = time.time()
    fm = fm or fmb.FM(name, device, pretrained=not a.no_pretrained)
    mm, _, _ = open_cache(vprefix(a, a.img_size))
    X = np.asarray(fmb.extract(fm, vprefix(a, a.img_size), len(mm), a.fm_batch, device), dtype=np.float32)
    z = np.load(f)
    p = sigmoid(((X - z["param_mu"]) / z["param_sd"]) @ z["param_W"].T + z["param_b"])
    np.save(pred_dir(a) / f"fm_{name}.npy", p.astype(np.float32))
    log(f"fm {name}: VinDr probe predictions ({(time.time() - t) / 60:.1f} min)")


def job_list(a) -> list[str]:
    fms = [] if a.skip_fm else list(a.fms)
    jobs = [f"fmnih_{n}" for n in fms[:4]] + ["sup"] + ([] if a.skip_xai else ["xai"])
    return jobs + [f"fmnih_{n}" for n in fms[4:]] + [f"fmvd_{n}" for n in fms]


def run_worker(a, device, order: list[str]):
    out = Path(a.out)
    data = None
    for job in order:
        if not roe.claim(out, f"x9_{job}"):
            continue
        log(f"job {job} started")
        try:
            if job == "sup":
                job_sup(a, device)
            elif job == "xai":
                job_xai(a, device)
            elif job.startswith("fmnih_"):
                data = data or roe.prepare_data(a)
                job_fmnih(a, data, device, job[len("fmnih_"):])
            elif job.startswith("fmvd_"):
                job_fmvd(a, device, job[len("fmvd_"):])
        except Exception as e:
            log(f"job {job} FAILED {e!r}")
            traceback.print_exc()
            (out / "errors").mkdir(exist_ok=True)
            (out / "errors" / f"{job}.txt").write_text(traceback.format_exc())


def spawn(argv, n_gpu: int, jobs: list[str]):
    base = list(argv) if argv is not None else sys.argv[1:]
    procs = []
    for k in range(max(1, n_gpu)):
        env = dict(os.environ)
        if n_gpu > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(k)
        cmd = [sys.executable, str(Path(__file__).resolve()), *base, "--phase", "worker", "--worker-id", str(k),
               "--t0", repr(T0), "--job-order", ",".join(jobs)]
        procs.append(subprocess.Popen(cmd, env=env))
    return procs


# ============================================================================== analysis helpers
def y_map(y14: np.ndarray) -> np.ndarray:
    return vd.map_nih_scores(y14.astype(float), NIH_LABELS).astype(int)


def auc1(y, p, w=None) -> float:
    return float(WeightedAUC(np.asarray(y), np.asarray(p, float))(w)[0])


def macro_ci(y, p, groups, cols, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    f = WeightedAUC(y[:, cols], p[:, cols])
    m0 = float(np.nanmean(f()))
    bs = [np.nanmean(f(w)) for w in patient_boot_weights(groups, n_boot, seed)]
    return m0, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def valid_cols(y, k: int) -> list[int]:
    return [j for j in range(y.shape[1]) if k <= y[:, j].sum() <= len(y) - k]


def any_score(p14: np.ndarray) -> np.ndarray:
    return 1.0 - np.prod(1.0 - np.clip(p14, 0, 1), axis=1)


def collect_models(a, nih: pd.DataFrame, ok: np.ndarray) -> dict:
    """name -> VinDr and NIH probabilities (seed ensembles for the supervised models)."""
    pid = nih["patient_id"].to_numpy()
    yall = nih_label_matrix(nih["raw_labels"]).astype(int)
    M = {}
    groups: dict[str, list] = {}
    for g, name, enc, size, rd in sup_runs(a):
        f = pred_dir(a) / f"{name}.npy"
        if f.exists():
            groups.setdefault(g, []).append((rd, f))
    for g, lst in groups.items():
        z0 = np.load(lst[0][0] / "preds.npz")
        vs = np.stack([sigmoid(np.load(rd / "preds.npz")["val_logits"].astype(np.float32)) for rd, _ in lst])
        ts = np.stack([sigmoid(np.load(rd / "preds.npz")["test_logits"].astype(np.float32)) for rd, _ in lst])
        xs = np.stack([sigmoid(np.load(f).astype(np.float32))[ok] for _, f in lst])
        M[g] = {"kind": "fine-tuned", "n_seeds": len(lst), "val": vs.mean(0), "test": ts.mean(0), "vd": xs.mean(0),
                "val_seeds": vs, "test_seeds": ts, "vd_seeds": xs, "yv": z0["val_y"].astype(int), "yt": z0["test_y"].astype(int),
                "val_rows": z0["val_rows"], "test_rows": z0["test_rows"]}
    for name in a.fms:
        fz, fp = cdir(a) / "fm" / f"{name}.npz", pred_dir(a) / f"fm_{name}.npy"
        if not (fz.exists() and fp.exists()):
            continue
        z = np.load(fz)
        vr, tr = z["val_rows"], z["test_rows"]
        M[f"fm_{name}"] = {"kind": "frozen probe", "n_seeds": 1, "val": z["val_p"], "test": z["test_p"], "vd": np.load(fp)[ok],
                           "yv": yall[vr], "yt": yall[tr], "val_rows": vr, "test_rows": tr}
    for m in M.values():
        m["val_pid"], m["test_pid"] = pid[m["val_rows"]], pid[m["test_rows"]]
    return M


def aligned_test(P1: dict, P2: dict):
    """NIH-test rows that both models scored, in one order."""
    common, i1, i2 = np.intersect1d(P1["test_rows"], P2["test_rows"], return_indices=True)
    return P1["yt"][i1], P1["test"][i1], P2["test"][i2], P1["test_pid"][i1]


# ============================================================================== T28 external AUROC
def t28_auroc(a, M, Y, any14, cols, out) -> dict:
    yM = Y["majority"]
    n = len(yM)
    rows_a, rows_b = [], []
    for name, P in M.items():
        pvd = vd.map_nih_scores(P["vd"], NIH_LABELS)
        pnt, ynt = vd.map_nih_scores(P["test"], NIH_LABELS), y_map(P["yt"])
        for j in cols:
            rows_a.append({"model": name, "kind": P["kind"], "finding": NAMES[j], "vindr_n_pos": int(yM[:, j].sum()),
                           "vindr_prevalence": float(yM[:, j].mean()), "vindr_auroc": auc1(yM[:, j], pvd[:, j]),
                           "nih_test_n_pos": int(ynt[:, j].sum()), "nih_test_auroc": auc1(ynt[:, j], pnt[:, j])})
            rows_a[-1]["drop"] = rows_a[-1]["nih_test_auroc"] - rows_a[-1]["vindr_auroc"]
        ya = P["yt"].any(1).astype(int)
        rows_a.append({"model": name, "kind": P["kind"], "finding": "Any abnormality (VinDr: any of 14; NIH: any of 14)",
                       "vindr_n_pos": int(any14.sum()), "vindr_prevalence": float(any14.mean()),
                       "vindr_auroc": auc1(any14, any_score(P["vd"])), "nih_test_n_pos": int(ya.sum()),
                       "nih_test_auroc": auc1(ya, any_score(P["test"]))})
        rows_a[-1]["drop"] = rows_a[-1]["nih_test_auroc"] - rows_a[-1]["vindr_auroc"]
        for rule, y in Y.items():
            c = valid_cols(y, a.min_pos)
            m, lo, hi = macro_ci(y, pvd, np.arange(n), c, a.n_boot)
            mt, lot, hit = macro_ci(ynt, pnt, P["test_pid"], c, a.n_boot)
            rows_b.append({"model": name, "kind": P["kind"], "n_seeds": P["n_seeds"], "reference": rule, "n_findings": len(c),
                           "findings": "; ".join(NAMES[j] for j in c), "vindr_macro_auroc": m, "vindr_ci95_low": lo,
                           "vindr_ci95_high": hi, "nih_test_macro_auroc": mt, "nih_ci95_low": lot, "nih_ci95_high": hit,
                           "drop": mt - m})
        log(f"T28 {name}: VinDr macro {rows_b[-2]['vindr_macro_auroc']:.4f} vs NIH test {rows_b[-2]['nih_test_macro_auroc']:.4f}")
    ta, tb = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    ta.to_csv(out / "tables" / "T28a_vindr_auroc_per_finding.csv", index=False)
    tb.to_csv(out / "tables" / "T28b_vindr_macro_auroc.csv", index=False)
    return {"T28b_majority": tb[tb.reference == "majority"].round(4).to_dict("records")}


def t28c_paired(a, M, yM, cols, out) -> pd.DataFrame:
    st = f"tuned{tuned_size(a)}"
    pairs = [(st, "stageA_convnext_tiny"), (st, f"tuned{a.img_size}")]
    pairs += [(f"stageA_{e}", "stageA_convnext_tiny") for e in STAGE_A if e != "convnext_tiny"]
    pairs += [(f"fm_{n}", "fm_imagenet_convnext_tiny") for n in a.fms if n != "imagenet_convnext_tiny"]
    pairs += [("fm_rad_dino", st), ("fm_biomedclip", st), ("fm_imagenet_convnext_tiny", "stageA_convnext_tiny")]
    rows = []
    n = len(yM)
    for x, y in pairs:
        if x not in M or y not in M:
            continue
        pa, pb = vd.map_nih_scores(M[x]["vd"], NIH_LABELS), vd.map_nih_scores(M[y]["vd"], NIH_LABELS)
        r = paired_macro_auc_diff(yM, pa, pb, np.arange(n), n_boot=a.n_boot, seed=1, cols=cols)
        yt, p1, p2, g = aligned_test(M[x], M[y])
        rt = paired_macro_auc_diff(y_map(yt), vd.map_nih_scores(p1, NIH_LABELS), vd.map_nih_scores(p2, NIH_LABELS), g,
                                   n_boot=a.n_boot, seed=1, cols=cols)
        rows.append({"model_a": x, "model_b": y, "vindr_diff": r["diff"], "vindr_ci95_low": r["diff_ci95_low"],
                     "vindr_ci95_high": r["diff_ci95_high"], "vindr_p_boot": r["p_boot"], "nih_test_diff": rt["diff"],
                     "nih_ci95_low": rt["diff_ci95_low"], "nih_ci95_high": rt["diff_ci95_high"], "nih_p_boot": rt["p_boot"]})
    t = pd.DataFrame(rows)
    if len(t):
        h = holm_bonferroni({f"{r.model_a}|{r.model_b}": max(r.vindr_p_boot, 1.0 / (a.n_boot + 1)) for r in t.itertuples()})
        t["vindr_holm_significant"] = [h[f"{r.model_a}|{r.model_b}"] for r in t.itertuples()]
    t.to_csv(out / "tables" / "T28c_vindr_paired_differences.csv", index=False)
    return t


def _sens_at_spec(s, ref, w, spec):
    sn, wn = s[~ref], w[~ref]
    o = np.argsort(sn, kind="stable")
    cum = np.cumsum(wn[o]) / wn.sum()
    t = sn[o][min(int(np.searchsorted(cum, spec)), len(sn) - 1)]
    return float((w[ref] * (s[ref] > t)).sum() / w[ref].sum())


def _spec_at_sens(s, ref, w, sens):
    sp, wp = s[ref], w[ref]
    o = np.argsort(-sp, kind="stable")
    cum = np.cumsum(wp[o]) / wp.sum()
    t = sp[o][min(int(np.searchsorted(cum, sens)), len(sp) - 1)]
    return float((w[~ref] * (s[~ref] < t)).sum() / w[~ref].sum())


def t28d_readers(a, M, marks, rad, cols, out) -> pd.DataFrame:
    """Each reader against the agreement of the other two. With three readers the reference is always the majority:
    a unanimous image enters as three reader slots (all correct), a 2-1 image as one (the dissenter, wrong), so the
    model is scored on the same images with weights 3 and 1."""
    st = f"tuned{tuned_size(a)}"
    models = [m for m in (st, "stageA_convnext_tiny", "fm_rad_dino") if m in M]
    rows, rrows, crows = [], [], []
    rng_w = list(patient_boot_weights(np.arange(len(marks)), a.n_boot_readers, 3))
    for j in cols:
        c = vd.VINDR_CLASSES.index(NAMES[j])
        mk = marks[:, :, c]
        v = mk.sum(1)
        ref = v >= 2
        w = np.where((v == 0) | (v == 3), 3.0, 1.0)

        def reader(wb):
            ww = w * wb
            return float((wb * 3 * (v == 3)).sum() / ww[ref].sum()), float((wb * 3 * (v == 0)).sum() / ww[~ref].sum())
        sens_r, spec_r = reader(np.ones(len(v)))
        boots_r = [reader(wb) for wb in rng_w]
        for m in models:
            s = vd.map_nih_scores(M[m]["vd"], NIH_LABELS)[:, j]
            se_m, sp_m = _sens_at_spec(s, ref, w, spec_r), _spec_at_sens(s, ref, w, sens_r)
            d_se, d_sp = [], []
            for wb, (sr, pr) in zip(rng_w, boots_r):
                d_se.append(_sens_at_spec(s, ref, w * wb, pr) - sr)
                d_sp.append(_spec_at_sens(s, ref, w * wb, sr) - pr)
            d_se, d_sp = np.array(d_se), np.array(d_sp)
            rows.append({"finding": NAMES[j], "model": m, "n_images": int(len(v)), "n_majority_pos": int(ref.sum()),
                         "n_unanimous_pos": int((v == 3).sum()), "n_split": int(((v == 1) | (v == 2)).sum()),
                         "reader_sensitivity": sens_r, "reader_specificity": spec_r,
                         "reader_sens_ci95": f"{np.percentile([b[0] for b in boots_r], 2.5):.3f}-{np.percentile([b[0] for b in boots_r], 97.5):.3f}",
                         "model_auroc_weighted": auc1(ref.astype(int), s, w),
                         "model_sens_at_reader_spec": se_m, "sens_diff": se_m - sens_r,
                         "sens_diff_ci95_low": float(np.percentile(d_se, 2.5)), "sens_diff_ci95_high": float(np.percentile(d_se, 97.5)),
                         "model_spec_at_reader_sens": sp_m, "spec_diff": sp_m - spec_r,
                         "spec_diff_ci95_low": float(np.percentile(d_sp, 2.5)), "spec_diff_ci95_high": float(np.percentile(d_sp, 97.5))})
            qs = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
            for t in qs[::-1]:
                crows.append({"finding": NAMES[j], "model": m, "fpr": float((w[~ref] * (s[~ref] >= t)).sum() / w[~ref].sum()),
                              "tpr": float((w[ref] * (s[ref] >= t)).sum() / w[ref].sum())})
        # each radiologist: slots where the other two agree
        for r_id in sorted({x for x in rad.ravel() if x}):
            sel = rad == r_id
            i, k = np.where(sel)
            others = mk[i].sum(1) - mk[i, k]
            agree = (others == 0) | (others == 2)
            if not agree.any():
                continue
            refr, vote = others[agree] == 2, mk[i, k][agree]
            if refr.sum() < a.min_reader_pos or (~refr).sum() < a.min_reader_pos:
                continue
            rrows.append({"finding": NAMES[j], "rad_id": r_id, "n_ref_pos": int(refr.sum()), "n_ref_neg": int((~refr).sum()),
                          "sensitivity": float(vote[refr].mean()), "specificity": float((~vote[~refr]).mean())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T28d_readers_vs_model.csv", index=False)
    pd.DataFrame(rrows).to_csv(out / "tables" / "T28d_radiologists.csv", index=False)
    pd.DataFrame(crows).to_csv(out / "tables" / "T28d_curves.csv", index=False)
    return t


def fit_temperature(p, y):
    from scipy.optimize import minimize_scalar

    z = np.log(np.clip(p, 1e-7, 1 - 1e-7)) - np.log(np.clip(1 - p, 1e-7, 1))

    def nll(t):
        q = np.clip(sigmoid(z / t), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def t28e_calibration(a, M, yM, cols, out) -> pd.DataFrame:
    st = f"tuned{tuned_size(a)}"
    rows = []
    for m in (st, "stageA_convnext_tiny", "fm_rad_dino"):
        if m not in M:
            continue
        P = M[m]
        temps = np.array([fit_temperature(P["val"][:, k], P["yv"][:, k]) for k in range(len(NIH_LABELS))])

        def ts(p):
            z = np.log(np.clip(p, 1e-7, 1 - 1e-7)) - np.log(np.clip(1 - p, 1e-7, 1))
            return sigmoid(z / temps)
        for setname, p, y in (("NIH test", P["test"], y_map(P["yt"])), ("VinDr", P["vd"], yM)):
            for cal, q in (("raw", p), ("NIH-val temperature", ts(p))):
                qm = vd.map_nih_scores(q, NIH_LABELS)
                for j in cols:
                    rows.append({"model": m, "set": setname, "calibration": cal, "finding": NAMES[j],
                                 "ece": expected_calibration_error(y[:, j], qm[:, j]), "mean_predicted": float(qm[:, j].mean()),
                                 "observed_prevalence": float(y[:, j].mean())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T28e_vindr_calibration.csv", index=False)
    return t


def t28f_subgroups(a, M, yM, hdr: pd.DataFrame, cols, out) -> pd.DataFrame:
    st = f"tuned{tuned_size(a)}"
    if hdr is None or not len(hdr) or "sex" not in hdr:
        return pd.DataFrame()
    groups = {}
    sex = hdr["sex"].fillna("").astype(str)
    for s_ in ("M", "F"):
        groups[("sex", s_)] = (sex == s_).to_numpy()
    age = pd.to_numeric(hdr["age"], errors="coerce").to_numpy()
    for lab_, lo, hi in (("<40", 0, 40), ("40-59", 40, 60), (">=60", 60, 200)):
        groups[("age", lab_)] = (age >= lo) & (age < hi)
    man = hdr["manufacturer"].fillna("").astype(str)
    for mname in man[man != ""].value_counts().index[:4]:
        groups[("manufacturer", mname)] = (man == mname).to_numpy()
    rows = []
    for m in (st, "stageA_convnext_tiny", "fm_rad_dino"):
        if m not in M:
            continue
        p = vd.map_nih_scores(M[m]["vd"], NIH_LABELS)
        for (var, lev), sel in groups.items():
            if sel.sum() < a.min_group:
                continue
            ys, ps = yM[sel], p[sel]
            c = [j for j in cols if 10 <= ys[:, j].sum() <= len(ys) - 10]
            if not c:
                continue
            mm, lo, hi = macro_ci(ys, ps, np.arange(len(ys)), c, a.n_boot)
            rows.append({"model": m, "variable": var, "level": lev, "n_images": int(sel.sum()), "n_findings": len(c),
                         "any_mapped_finding_prevalence": float(ys[:, cols].any(1).mean()), "macro_auroc": mm,
                         "ci95_low": lo, "ci95_high": hi})
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T28f_vindr_subgroups.csv", index=False)
    return t


# ============================================================================== T29 deferral transfer
def t29_deferral(a, M, yM, cols, out) -> dict:
    st = f"tuned{tuned_size(a)}"
    res = {k: [] for k in ("T29a", "T29b", "T29c", "T29c_priors", "T29d", "T29e")}
    curves = {}
    for m in (st, "stageA_convnext_tiny"):
        if m not in M:
            continue
        P = M[m]
        pv, pt, px = P["val"], P["test"], P["vd"]
        thr = np.array([youden_threshold(P["yv"][:, k], pv[:, k]) for k in range(len(NIH_LABELS))])

        def mapped_calls(p):
            return (vd.map_nih_scores(recentre(p, thr), NIH_LABELS)[:, cols] >= 0.5).astype(int)
        yvm, ytm, yxm = y_map(P["yv"])[:, cols], y_map(P["yt"])[:, cols], yM[:, cols]
        cv, ct, cx = mapped_calls(pv), mapped_calls(pt), mapped_calls(px)
        lv, lt, lx = (cv != yvm).mean(1), (ct != ytm).mean(1), (cx != yxm).mean(1)
        sv, s_t, sx = case_margin(pv, thr), case_margin(pt, thr), case_margin(px, thr)
        uv = np.unique(P["val_pid"])
        deploy = {"NIH test": (s_t, lt), "VinDr": (sx, lx)}
        # T29a: calibrate on NIH-validation halves, deploy
        for dname, (sd, ld) in deploy.items():
            r_full = float(ld.mean())
            for off in a.offsets:
                al = r_full - off
                if al <= 0:
                    continue
                cov, viol, risk = [], [], []
                for rep in range(a.n_splits):
                    rng = np.random.default_rng(1000 + rep)
                    cal = np.isin(P["val_pid"], rng.choice(uv, len(uv) // 2, replace=False))
                    c = calibrate_selective(sv[cal], lv[cal], al, delta=a.delta)
                    e = evaluate_selective(sd, ld, c["lambda"])
                    cov.append(e["coverage"])
                    viol.append((e["coverage"] > 0) and (e["risk_accepted"] > al))
                    risk.append(e["risk_accepted"])
                res["T29a"].append({"model": m, "deployed_on": dname, "target_offset": off, "alpha": round(al, 4),
                                    "nih_val_risk_full": float(lv.mean()), "deployed_risk_full": r_full,
                                    "violation_rate": float(np.mean(viol)), "coverage_mean": float(np.mean(cov)),
                                    "risk_accepted_mean": float(np.nanmean(risk)) if np.isfinite(risk).any() else np.nan})
        # T29b: n labelled VinDr images
        r_x = float(lx.mean())
        n = len(lx)
        for n_cal in a.n_cal:
            if n_cal >= n - 200:
                continue
            for off in a.offsets[:2]:
                al = r_x - off
                cov, viol = [], []
                for rep in range(a.n_splits):
                    rng = np.random.default_rng(5000 + rep)
                    cal = np.zeros(n, bool)
                    cal[rng.choice(n, n_cal, replace=False)] = True
                    c = calibrate_selective(sx[cal], lx[cal], al, delta=a.delta)
                    e = evaluate_selective(sx[~cal], lx[~cal], c["lambda"])
                    cov.append(e["coverage"])
                    viol.append((e["coverage"] > 0) and (e["risk_accepted"] > al))
                cov = np.array(cov)
                res["T29b"].append({"model": m, "n_calibration_images": n_cal, "target_offset": off, "alpha": round(al, 4),
                                    "violation_rate": float(np.mean(viol)), "coverage_mean": float(cov.mean()),
                                    "coverage_p05": float(np.quantile(cov, 0.05)), "frac_splits_certified": float((cov > 0).mean())})
        log(f"T29a/b {m} done")
        # T29c: label-shift reweighting of NIH validation (no VinDr labels for BBSE)
        kv, kx = rx.kbin(yvm), rx.kbin(yxm)
        q_hat = rx.bbse_prior(rx.kbin(cv), kv, rx.kbin(cx))
        q_true = np.bincount(kx, minlength=4) / len(kx)
        p_val = np.bincount(kv, minlength=4) / len(kv)
        res["T29c_priors"].append({"model": m, **{f"nih_val_k{j}": float(p_val[j]) for j in range(4)},
                                   **{f"vindr_true_k{j}": float(q_true[j]) for j in range(4)},
                                   **{f"vindr_bbse_k{j}": float(q_hat[j]) for j in range(4)}})
        for wname, q in (("unweighted", None), ("BBSE label-shift weights (no VinDr labels)", q_hat),
                         ("oracle label-shift weights (true VinDr label counts)", q_true)):
            w_all = np.ones(len(kv)) if q is None else (q / np.maximum(p_val, 1e-9))[kv]
            for off in a.offsets:
                al = r_x - off
                if al <= 0:
                    continue
                cov, viol = [], []
                for rep in range(a.n_splits):
                    rng = np.random.default_rng(1000 + rep)
                    cal = np.isin(P["val_pid"], rng.choice(uv, len(uv) // 2, replace=False))
                    c = rx.calibrate_weighted(sv[cal], lv[cal], w_all[cal], al, delta=a.delta)
                    e = evaluate_selective(sx, lx, c["lambda"])
                    cov.append(e["coverage"])
                    viol.append((e["coverage"] > 0) and (e["risk_accepted"] > al))
                res["T29c"].append({"model": m, "weights": wname, "target_offset": off, "alpha": round(al, 4),
                                    "violation_rate": float(np.mean(viol)), "coverage_mean": float(np.mean(cov)),
                                    "weighted_val_risk_full": float((w_all * lv).sum() / w_all.sum()), "vindr_risk_full": r_x})
        # T29d: accepted vs deferred at the NIH-validation 20% deferral
        dlt = delta_for_target(pv, thr, a.target_deferral)
        for dname, (sd, ld) in deploy.items():
            defer = sd < dlt
            err = ld > 0
            res["T29d"].append({"model": m, "set": dname, "n_cases": int(len(ld)), "target_val_deferral": a.target_deferral,
                                "deferral_rate": float(defer.mean()), "accuracy_all": float(1 - ld.mean()),
                                "accuracy_accepted": float(1 - ld[~defer].mean()) if (~defer).any() else np.nan,
                                "accuracy_deferred": float(1 - ld[defer].mean()) if defer.any() else np.nan,
                                "error_cases": float(err.mean()), "margin_auroc_for_error_cases": auc1(err.astype(int), -sd)})
        # T29e: deferral scores on VinDr
        sc = rx.scores(P["vd_seeds"], thr)
        ref_s = sc["min threshold margin (ours)"]
        boots = list(rx.boot_weights(np.arange(len(lx)), a.n_boot_aurc, 7))
        curves[m] = {}
        for name, s in sc.items():
            d = [rx.aurc(s, lx, w) - rx.aurc(ref_s, lx, w) for w in boots]
            res["T29e"].append({"model": m, "score": name, "aurc": rx.aurc(s, lx), "oracle_aurc": rx.aurc(-lx, lx),
                                "aurc_minus_ours": rx.aurc(s, lx) - rx.aurc(ref_s, lx), "diff_ci95_low": float(np.percentile(d, 2.5)),
                                "diff_ci95_high": float(np.percentile(d, 97.5)), "risk_at_50pct": rx.risk_at(s, lx, 0.5),
                                "risk_at_80pct": rx.risk_at(s, lx, 0.8), "risk_full": r_x})
        log(f"T29c-e {m} done")
    names = {"T29a": "T29a_deferral_nihval_to_vindr", "T29b": "T29b_deferral_vindr_labelled", "T29c": "T29c_deferral_label_shift",
             "T29c_priors": "T29c_priors", "T29d": "T29d_deferral_accepted_vs_deferred", "T29e": "T29e_deferral_scores_vindr"}
    for k, v in res.items():
        pd.DataFrame(v).to_csv(out / "tables" / f"{names[k]}.csv", index=False)
    return {k: pd.DataFrame(v).round(4).to_dict("records") for k, v in res.items() if k in ("T29a", "T29d")}


# ============================================================================== T30 pointing game
def t30_pointing(a, out) -> pd.DataFrame:
    xdir = cdir(a) / "xai"
    files = sorted(xdir.glob("pointing_*.csv")) if xdir.exists() else []
    if not files:
        return pd.DataFrame()
    st = tuned_size(a)
    rows, prow = [], []
    data = {}
    for f in files:
        model, meth = f.stem[len("pointing_"):].rsplit("_", 1)
        d = pd.read_csv(f)
        data[(model, meth)] = d
    for (model, meth), d in data.items():
        lo, hi = cluster_boot_mean(d.hit.to_numpy(float), d.row.to_numpy(), n_boot=a.n_boot)
        g = data.get((model, "gradcam"))
        p_mc = mcnemar_exact(d.hit.to_numpy(), g.hit.to_numpy()) if (g is not None and meth != "gradcam" and len(g) == len(d)) else np.nan
        rows.append({"model": model, "method": meth, "n_pairs": int(len(d)), "hit_rate": float(d.hit.mean()), "hit_ci95_low": lo,
                     "hit_ci95_high": hi, "chance": float(d.chance.mean()), "mcnemar_p_vs_gradcam": p_mc})
        for fnd, g2 in d.groupby("finding"):
            prow.append({"model": model, "method": meth, "finding": fnd, "n_pairs": int(len(g2)), "hit_rate": float(g2.hit.mean()),
                         "chance": float(g2.chance.mean())})
    t = pd.DataFrame(rows)
    if a.finalized:
        f17 = Path(a.finalized) / "tables" / "T17_saliency_methods.csv"
        if f17.exists():
            n = pd.read_csv(f17)
            key = {f"stageA_{e}": e for e in XAI_ENCODERS} | {f"tuned{st}": f"{ENC}-tuned{st}"}
            n = n.rename(columns={"model": "nih_model", "hit_rate": "nih_hit_rate", "chance": "nih_chance", "n_boxes": "nih_n_boxes"})
            t["nih_model"] = t.model.map(key)
            t = t.merge(n[["nih_model", "method", "nih_n_boxes", "nih_hit_rate", "nih_chance"]], on=["nih_model", "method"], how="left")
    t.to_csv(out / "tables" / "T30_vindr_pointing_game.csv", index=False)
    pd.DataFrame(prow).to_csv(out / "tables" / "T30b_vindr_pointing_per_finding.csv", index=False)
    return t


# ============================================================================== figures
def pretty(m: str) -> str:
    if m.startswith("stageA_"):
        return f"{m[7:]} (fine-tuned, 224 px)"
    if m.startswith("tuned"):
        return f"ConvNeXt-T tuned ({m[5:]} px)"
    if m.startswith("fm_"):
        return f"{m[3:]} (frozen probe)"
    return m


def figures(out: Path):
    import matplotlib.pyplot as plt

    style()
    tab = out / "tables"
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    # F17 NIH test vs VinDr macro AUROC
    f = tab / "T28b_vindr_macro_auroc.csv"
    if f.exists():
        t = pd.read_csv(f)
        t = t[t.reference == "majority"].sort_values("vindr_macro_auroc")
        fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(t) + 1.2))
        yy = np.arange(len(t))
        col = np.where(t.kind == "frozen probe", "#DD8452", "#4C72B0")
        ax.hlines(yy, t.vindr_macro_auroc, t.nih_test_macro_auroc, color="0.75", lw=1)
        ax.errorbar(t.vindr_macro_auroc, yy, xerr=[t.vindr_macro_auroc - t.vindr_ci95_low, t.vindr_ci95_high - t.vindr_macro_auroc],
                    fmt="none", ecolor="0.4", lw=0.8)
        ax.scatter(t.vindr_macro_auroc, yy, c=col, s=22, zorder=3, label="VinDr (external)")
        ax.scatter(t.nih_test_macro_auroc, yy, facecolors="none", edgecolors=col, s=22, zorder=3, label="NIH test (internal)")
        ax.set_yticks(yy, [pretty(m) for m in t.model])
        ax.set_xlabel(f"macro AUROC over the {int(t.n_findings.iloc[0])} shared findings")
        ax.legend(loc="lower right", fontsize=7)
        ax.set_title("Same findings, NIH test vs VinDr (majority of 3 radiologists)")
        fig.savefig(figs / "F17_external_vindr_auroc.png", bbox_inches="tight", dpi=200)
        plt.close(fig)
    # F18 readers vs model
    fr, fc, frad = tab / "T28d_readers_vs_model.csv", tab / "T28d_curves.csv", tab / "T28d_radiologists.csv"
    if fr.exists() and fc.exists():
        r, c = pd.read_csv(fr), pd.read_csv(fc)
        rr = pd.read_csv(frad) if frad.exists() and frad.stat().st_size > 5 else pd.DataFrame(columns=["finding"])
        fnds = list(dict.fromkeys(r.finding))
        nc = 3
        nr = int(np.ceil(len(fnds) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(7.2, 2.3 * nr), squeeze=False)
        mcol = {m: k for m, k in zip(dict.fromkeys(r.model), ("#4C72B0", "#8C8C8C", "#DD8452"))}
        for ax, fnd in zip(axes.ravel(), fnds):
            for m, g in c[c.finding == fnd].groupby("model", sort=False):
                ax.plot(g.fpr, g.tpr, color=mcol.get(m, "k"), lw=1.1, label=pretty(m))
            q = rr[rr.finding == fnd]
            ax.scatter(1 - q.specificity, q.sensitivity, s=8, color="0.55", zorder=3, label="each radiologist")
            x = r[r.finding == fnd].iloc[0]
            ax.scatter([1 - x.reader_specificity], [x.reader_sensitivity], marker="D", s=26, color="#C44E52", zorder=4,
                       label="radiologists pooled")
            ax.plot([0, 1], [0, 1], ":", color="0.8", lw=0.8)
            ax.set_title(fnd, fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        for ax in axes.ravel()[len(fnds):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("1 - specificity")
        for ax in axes[:, 0]:
            ax.set_ylabel("sensitivity")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, frameon=False)
        fig.savefig(figs / "F18_vindr_readers_vs_model.png", bbox_inches="tight", dpi=200)
        plt.close(fig)
    # F19 deferral transfer
    fa, fb = tab / "T29a_deferral_nihval_to_vindr.csv", tab / "T29b_deferral_vindr_labelled.csv"
    readable = lambda f: f.exists() and f.stat().st_size > 5  # noqa: E731
    if readable(fa):
        ta = pd.read_csv(fa)
        tb = pd.read_csv(fb) if readable(fb) else pd.DataFrame(columns=["model", "target_offset", "n_calibration_images", "coverage_mean"])
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for (m, dname), g in ta.groupby(["model", "deployed_on"], sort=False):
            axes[0].plot(g.target_offset, g.violation_rate, marker="o" if dname == "VinDr" else "s", lw=1,
                         color="#C44E52" if dname == "VinDr" else "#4C72B0", ls="-" if m.startswith("tuned") else "--",
                         label=f"{pretty(m)} -> {dname}")
        axes[0].axhline(0.1, color="0.6", ls=":", lw=0.8)
        axes[0].set_xlabel("target risk below the deployed full risk")
        axes[0].set_ylabel("violation rate")
        axes[0].set_title("Calibrated on NIH validation", loc="left")
        axes[0].legend(fontsize=6)
        for (m, off), g in tb.groupby(["model", "target_offset"], sort=False):
            axes[1].plot(g.n_calibration_images, g.coverage_mean, marker="o", lw=1, ls="-" if m.startswith("tuned") else "--",
                         label=f"{pretty(m)}, offset {off:g}")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("labelled VinDr images used for calibration")
        axes[1].set_ylabel("coverage under the guarantee")
        axes[1].set_title("Calibrated on VinDr images", loc="left")
        axes[1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(figs / "F19_vindr_deferral_transfer.png", bbox_inches="tight", dpi=200)
        plt.close(fig)
    # F20 pointing game NIH vs VinDr
    fp = tab / "T30_vindr_pointing_game.csv"
    if fp.exists() and fp.stat().st_size > 5:
        t = pd.read_csv(fp)
        t["label"] = [f"{pretty(m)} {k}" for m, k in zip(t.model, t.method)]
        t = t.sort_values("hit_rate")
        fig, ax = plt.subplots(figsize=(7.2, 0.25 * len(t) + 1.2))
        yy = np.arange(len(t))
        ax.errorbar(t.hit_rate, yy, xerr=[t.hit_rate - t.hit_ci95_low, t.hit_ci95_high - t.hit_rate], fmt="o", ms=4,
                    color="#4C72B0", lw=0.8, label="VinDr hit rate")
        if "nih_hit_rate" in t:
            ax.scatter(t.nih_hit_rate, yy, facecolors="none", edgecolors="#4C72B0", s=22, label="NIH hit rate (nb05)")
        ax.scatter(t.chance, yy, marker="|", color="0.5", s=40, label="chance (box area)")
        ax.set_yticks(yy, t.label)
        ax.set_xlabel("pointing-game hit rate (saliency peak inside a reader's box)")
        ax.legend(fontsize=7, loc="lower right")
        fig.savefig(figs / "F20_vindr_pointing_game.png", bbox_inches="tight", dpi=200)
        plt.close(fig)


# ============================================================================== notebook 08 fix
def rerun_t27c(a, nih: pd.DataFrame, out: Path) -> list:
    """Notebook 08's T27c (deferral scores) again, with the AURC bootstrap fixed: before, a replicate whose top-ranked
    case had weight 0 gave 0/0, so about a third of replicates were NaN and the CIs came out NaN. Point estimates
    were not affected. Only T27c (and F16) are kept; A1 is skipped and A2 is run once at a single offset."""
    import copy

    b = copy.copy(a)
    b.out = str(out / "nb08_t27c_rerun")
    b.n_cal_patients, b.a1_offsets, b.a3_offset, b.n_boot = [], [0.02], 0.02, a.n_boot_t27c
    for d in ("tables", "figures"):
        (Path(b.out) / d).mkdir(parents=True, exist_ok=True)
    t = time.time()
    rx.deferral_extras(b, nih, Path(b.out))
    for f in ("T27a.csv", "T27b.csv", "T27b_priors.csv"):
        (Path(b.out) / "tables" / f).unlink(missing_ok=True)
    log(f"notebook 08 T27c rerun done ({(time.time() - t) / 60:.1f} min)")
    return pd.read_csv(Path(b.out) / "tables" / "T27c.csv").round(4).to_dict("records")


# ============================================================================== parent
def analyse(a, nih: pd.DataFrame, out: Path) -> dict:
    lab = load_labels(a)
    ok = lab["ok"]
    votes, marks, rad = lab["votes"][ok], lab["marks"][ok], lab["rad"][ok]
    Y = {r: vd.mapped_targets(votes, r)[0] for r in ("any", "majority", "unanimous")}
    yM = Y["majority"]
    cols = valid_cols(yM, a.min_pos)
    any14 = (votes >= 2).any(1).astype(int)
    hf = cdir(a) / "headers.csv"
    hdr = pd.read_csv(hf)[ok].reset_index(drop=True) if hf.exists() else None
    M = collect_models(a, nih, ok)
    s = {"vindr_images_used": int(ok.sum()), "vindr_images_total": int(len(ok)), "findings_evaluated": [NAMES[j] for j in cols],
         "vindr_majority_prevalence": {NAMES[j]: round(float(yM[:, j].mean()), 4) for j in range(len(NAMES))},
         "vindr_any_abnormality_majority": round(float(any14.mean()), 4), "models": {m: P["kind"] for m, P in M.items()}}
    if hdr is not None and "photometric" in hdr:
        s["dicom_headers"] = {"voi_lut_share": float(hdr["voi_lut"].astype(str).str.lower().eq("true").mean()),
                              "monochrome1_share": float((hdr["photometric"] == "MONOCHROME1").mean()),
                              "sex_counts": hdr["sex"].fillna("").astype(str).value_counts().to_dict(),
                              "age_known_share": float(pd.to_numeric(hdr["age"], errors="coerce").notna().mean()),
                              "manufacturers": hdr["manufacturer"].fillna("").astype(str).value_counts().head(6).to_dict()}
    steps = [("T28ab", lambda: t28_auroc(a, M, Y, any14, cols, out)),
             ("T28c", lambda: {"T28c": t28c_paired(a, M, yM, cols, out).round(4).to_dict("records")}),
             ("T28d", lambda: {"T28d": t28d_readers(a, M, marks, rad, cols, out).round(4).to_dict("records")}),
             ("T28e", lambda: {"T28e_macro": t28e_calibration(a, M, yM, cols, out).groupby(["model", "set", "calibration"])
                               [["ece", "mean_predicted", "observed_prevalence"]].mean().round(4).reset_index().to_dict("records")}),
             ("T28f", lambda: {"T28f": t28f_subgroups(a, M, yM, hdr, cols, out).round(4).to_dict("records")}),
             ("T29", lambda: t29_deferral(a, M, yM, cols, out)),
             ("T30", lambda: {"T30": t30_pointing(a, out).round(4).to_dict("records")})]
    s["analysis_errors"] = {}
    for name, fn in steps:
        try:
            s.update(fn())
            log(f"{name} done")
        except Exception as e:
            traceback.print_exc()
            s["analysis_errors"][name] = repr(e)
    return s


def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="nb01 results (manifests, Stage-A weights and predictions)")
    ap.add_argument("--tuned", required=True, help="nb04 results (tuned weights)")
    ap.add_argument("--finalized", default=None, help="nb05 results (tuned 224 px runs, T17)")
    ap.add_argument("--vindr-root", default=None, help="folder with the competition's train.csv and train/ (found if omitted)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--xai-seed", type=int, default=13)
    ap.add_argument("--xai-per-label", type=int, default=150)
    ap.add_argument("--fms", nargs="+", default=FM_ORDER)
    ap.add_argument("--skip-fm", action="store_true")
    ap.add_argument("--skip-xai", action="store_true")
    ap.add_argument("--sup-groups", nargs="*", default=None,
                    help="only these supervised groups (e.g. tuned320 stageA_convnext_tiny); default all")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--fm-batch", type=int, default=256)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-readers", type=int, default=500)
    ap.add_argument("--n-boot-aurc", type=int, default=300)
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--offsets", nargs="+", type=float, default=[0.01, 0.02, 0.05])
    ap.add_argument("--n-cal", nargs="+", type=int, default=[25, 50, 100, 200, 400, 800, 1600, 3200])
    ap.add_argument("--target-deferral", type=float, default=0.2)
    ap.add_argument("--min-pos", type=int, default=20)
    ap.add_argument("--min-reader-pos", type=int, default=10)
    ap.add_argument("--min-group", type=int, default=200)
    ap.add_argument("--wait-hours", type=float, default=8.0)
    ap.add_argument("--no-pretrained", action="store_true", help="local tests only")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only (NIH)")
    ap.add_argument("--max-vindr", type=int, default=None, help="smoke tests only (VinDr)")
    ap.add_argument("--analysis-only", action="store_true", help="redo the tables from the scratch cache")
    ap.add_argument("--skip-t27c-rerun", action="store_true")
    ap.add_argument("--n-boot-t27c", type=int, default=500)
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--job-order", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.t0:
        T0 = a.t0
    fin.T0 = rx.T0 = T0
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
    nih = roe.read_table(next((out / "manifests").glob("nih_manifest.*")))
    nih = nih[nih["image_path"].notna()].reset_index(drop=True)
    summary = {"errors": {}, "tuned_size": tuned_size(a)}
    procs = []
    if not a.analysis_only:
        root = Path(a.vindr_root) if a.vindr_root else vd.find_vindr()
        if root is None:
            raise SystemExit("VinBigData competition data not found: add the competition "
                             "'vinbigdata-chest-xray-abnormalities-detection' as an input (its rules must be accepted)")
        ids = sorted(pd.read_csv(root / "train.csv", usecols=["image_id"])["image_id"].unique().tolist())
        if a.max_vindr:
            ids = ids[:a.max_vindr]
        paths = [str(root / "train" / f"{i}.dicom") for i in ids]
        log(f"VinDr: {len(ids)} labelled images at {root}")
        _, votes, n_readers, boxes = vd.read_annotations(root / "train.csv", ids)
        rad, marks, ok3 = vd.reader_marks(root / "train.csv", ids)
        np.savez(cdir(a) / "labels.npz", votes=votes, n_readers=n_readers, ok3=ok3, marks=marks, rad=rad.astype(str),
                 image_ids=np.array(ids))
        boxes.to_csv(cdir(a) / "boxes.csv", index=False)
        summary["vindr_readers_per_image"] = pd.Series(n_readers).value_counts().sort_index().to_dict()
        if not a.skip_fm:
            roe.prepare_data(a)  # NIH 224 px cache for the probes, built before the workers start
        n_gpu = torch.cuda.device_count()
        jobs = job_list(a)
        procs = spawn(argv, n_gpu, jobs) if n_gpu > 0 else []
        sizes = sorted({a.img_size, tuned_size(a)})
        if not all(vindr_ready(a, s) for s in sizes):
            t = time.time()
            log(f"decoding {len(paths)} DICOMs into {sizes} px caches")
            hdr = vd.build_dicom_cache(paths, {s: vprefix(a, s) for s in sizes}, workers=a.cache_workers, log=log)
            hdr.to_csv(cdir(a) / "headers.csv", index=False)
            n_fail = int(hdr["error"].notna().sum()) if "error" in hdr else 0
            summary["dicom_failed"] = n_fail
            if n_fail:
                summary["dicom_errors_head"] = hdr["error"].dropna().head(5).tolist()
            log(f"VinDr caches done in {(time.time() - t) / 60:.1f} min, failed={n_fail}")
        if not a.skip_t27c_rerun:  # CPU, while the GPUs work
            try:
                summary["T27c_rerun"] = rerun_t27c(a, nih, out)
            except Exception as e:
                traceback.print_exc()
                summary["errors"]["T27c_rerun"] = repr(e)
        if not procs:
            run_worker(a, device, jobs)
        summary["worker_exit_codes"] = [p.wait() for p in procs]
    summary |= analyse(a, nih, out)
    try:
        figures(out)
    except Exception as e:
        traceback.print_exc()
        summary["errors"]["figures"] = repr(e)
    if (out / "errors").exists():
        summary["job_errors"] = {f.stem: f.read_text()[-600:] for f in (out / "errors").glob("*.txt")}
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_external_vindr.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
