#!/usr/bin/env python
"""Notebook 10: the fixes that notebooks 08 and 09 asked for (GPU T4 x2, internet on).

    python scripts/run_final_fixes.py --src <nb01>/results --tuned <nb04>/results --finalized <nb05>/results \
        --vindr-root <competition folder> --out /kaggle/working/results

1. Deferral by mean binary entropy (CPU, from saved predictions). Notebook 08 found our threshold-margin score the
   worst of five, and notebook 05's robustness (T19) and accepted-vs-deferred (T21) results used it. T19e repeats T19
   on notebook 05's corrupted-image predictions with both scores; T21e repeats T21 on NIH test and IU.
2. ResNet-50 retrained (GPU). Stage A's ResNet-50 (5 epochs, AdamW 3e-4) reached 0.776 on NIH test, about 0.04 below
   published ResNet-50s. Two recipes (AdamW 1e-4 and 3e-4, up to 10 epochs, patience 3) are tried on seed 13; the one
   with the higher validation macro AUROC is trained on seeds 42 and 2026. Selection uses validation only. T32
   compares old and new on NIH test, IU and VinDr.
3. Age vs case mix on VinDr (T31). Notebook 09 found macro AUROC falling from 0.92 (<40) to 0.81 (>=60), while the
   share of images with any finding rose from 23% to 75%. T31 separates the two: per-finding AUROC by age band, a
   fixed set of findings, clean negatives (images with no VinDr finding), and positives and negatives reweighted to
   the pooled number of other findings.

VinDr data stay in the scratch cache (competition rules: no redistribution); only aggregate tables are written.
Research code; not for clinical use.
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
import run_external_vindr as rev  # noqa: E402
import run_extras as rx  # noqa: E402
import run_finalize as fin  # noqa: E402
import run_open_experiments as roe  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data import vindr as vd  # noqa: E402
from medagent_fm.data.cache import open_cache  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import IU_FROM_NIH, NIH_LABELS, nih_label_matrix, sigmoid, youden_threshold  # noqa: E402
from medagent_fm.eval.metrics import WeightedAUC, paired_macro_auc_diff, patient_boot_weights  # noqa: E402

T0 = time.time()
WORKER = ""
RN = "resnet50"
CONFIGS = {"lr1e-4_ep10": (1e-4, 10), "lr3e-4_ep10": (3e-4, 10)}
SCORES = ("min threshold margin (ours)", "mean binary entropy")
AGE_BANDS = (("<40", 0, 40), ("40-59", 40, 60), (">=60", 60, 200))


def log(*m):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *m, flush=True)


# ============================================================================== 1. entropy deferral (CPU)
def seeds_probs(dirs, split):
    return np.stack([sigmoid(np.load(d / "preds.npz")[f"{split}_logits"].astype(np.float32)) for d in dirs])


def model_sets(a):
    st = int(fin.tuned_params(a)["img_size"])
    return (("stage_a", fin.run_dirs(a, "stage_a")), (f"tuned{st}", fin.run_dirs(a, "tuned")))


def t19e(a, nih, out) -> pd.DataFrame:
    rdir = Path(a.finalized) / "robust"
    if not (rdir / "rows.npy").exists():
        log("T19e: notebook 05's robust/ predictions not found; skipped")
        return pd.DataFrame()
    rows_r = np.load(rdir / "rows.npy")
    y = nih_label_matrix(nih["raw_labels"]).astype(int)[rows_r]
    res = []
    for mname, dirs in model_sets(a):
        fs = sorted(rdir.glob(f"{mname}_s*.npz"))
        if not fs or not dirs:
            continue
        vs = seeds_probs(dirs, "val")
        yv = np.load(dirs[0] / "preds.npz")["val_y"].astype(int)
        thr = np.array([youden_threshold(yv[:, k], vs.mean(0)[:, k]) for k in range(len(NIH_LABELS))])
        sv = rx.scores(vs, thr)
        cut = {s: float(np.quantile(sv[s], a.target_deferral)) for s in SCORES}
        Z = [np.load(f) for f in fs]
        for c in [c for c in Z[0].files if c != "rows"]:
            ps = np.stack([sigmoid(z[c].astype(np.float32)) for z in Z])
            p = ps.mean(0)
            loss = ((p >= thr) != (y == 1)).mean(1)
            sc = rx.scores(ps, thr)
            for s in SCORES:
                d = sc[s] < cut[s]
                res.append({"model": mname, "condition": c, "score": s, "n_images": int(len(p)), "n_seeds": len(Z),
                            "deferral_rate": float(d.mean()), "accuracy_all": float(1 - loss.mean()),
                            "accuracy_accepted": float(1 - loss[~d].mean()) if (~d).any() else np.nan,
                            "accuracy_deferred": float(1 - loss[d].mean()) if d.any() else np.nan,
                            "aurc": rx.aurc(sc[s], loss)})
    t = pd.DataFrame(res)
    t.to_csv(out / "tables" / "T19e_robustness_deferral_entropy.csv", index=False)
    return t


def t21e(a, out) -> pd.DataFrame:
    res = []
    for mname, dirs in model_sets(a):
        if not dirs:
            continue
        z0 = np.load(dirs[0] / "preds.npz")
        vs, ts, is_ = seeds_probs(dirs, "val"), seeds_probs(dirs, "test"), seeds_probs(dirs, "iu")
        yv, yt, yi = z0["val_y"].astype(int), z0["test_y"].astype(int), z0["iu_y"].astype(int)
        names = list(z0["iu_label_names"])
        thr = np.array([youden_threshold(yv[:, k], vs.mean(0)[:, k]) for k in range(len(NIH_LABELS))])
        sv = rx.scores(vs, thr)
        cut = {s: float(np.quantile(sv[s], a.target_deferral)) for s in SCORES}
        mp = 20 if not a.max_images else 2
        tg = [t for t in IU_FROM_NIH if t in names and mp <= yi[:, names.index(t)].sum() <= len(yi) - mp]
        if not tg:
            log(f"T21e: no IU label with >= {mp} positives for {mname}; skipped")
            continue

        def mapped_loss(p, y, iu):
            calls, ys = [], []
            for t in tg:
                srcs = [NIH_LABELS.index(s) for s in IU_FROM_NIH[t]]
                calls.append((p[:, srcs] >= thr[srcs]).any(1))
                ys.append(y[:, names.index(t)] if iu else y[:, srcs].max(1))
            return (np.stack(calls, 1) != (np.stack(ys, 1) == 1)).mean(1)
        for split, ps, y, iu in (("NIH test", ts, yt, False), ("IU external", is_, yi, True)):
            loss = mapped_loss(ps.mean(0), y, iu)
            sc = rx.scores(ps, thr)
            for s in SCORES:
                d = sc[s] < cut[s]
                res.append({"model": mname, "set": split, "score": s, "n_cases": int(len(loss)), "mapped_labels": "; ".join(tg),
                            "deferral_rate": float(d.mean()), "accuracy_all": float(1 - loss.mean()),
                            "accuracy_accepted": float(1 - loss[~d].mean()) if (~d).any() else np.nan,
                            "accuracy_deferred": float(1 - loss[d].mean()) if d.any() else np.nan,
                            "aurc": rx.aurc(sc[s], loss)})
    t = pd.DataFrame(res)
    t.to_csv(out / "tables" / "T21e_deferral_entropy_nih_iu.csv", index=False)
    return t


# ============================================================================== 2. ResNet-50 (GPU)
def cfg_args(a, name: str):
    b = copy.copy(a)
    lr, ep = CONFIGS[name]
    b.out, b.lr, b.epochs, b.patience = str(Path(a.out) / "resnet50" / name), lr, ep, a.rn_patience
    (Path(b.out) / "runs").mkdir(parents=True, exist_ok=True)
    return b


def run_metrics(a, name: str, seed: int):
    f = Path(a.out) / "resnet50" / name / "runs" / f"{RN}_s{seed}" / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


def best_config(a, wait: bool = True) -> str | None:
    t = time.time()
    while True:
        ms = {c: run_metrics(a, c, a.seeds[0]) for c in CONFIGS}
        failed = [c for c in CONFIGS if (Path(a.out) / "errors" / f"rn_{c}_s{a.seeds[0]}.txt").exists()]
        if all(ms[c] is not None or c in failed for c in CONFIGS):
            ok = {c: m["best_val_macro_auroc"] for c, m in ms.items() if m}
            return max(ok, key=ok.get) if ok else None
        if not wait or time.time() - t > a.wait_hours * 3600:
            return None
        time.sleep(30)


def job_train(a, data, device, cfg: str, seed: int):
    b = cfg_args(a, cfg)
    roe.train_one(b, data, RN, seed, device, deadline=T0 + a.time_budget_h * 3600)


def new_rn_dirs(a) -> list[Path]:
    c = best_config(a, wait=False)
    if not c:
        return []
    base = Path(a.out) / "resnet50" / c / "runs"
    return [base / f"{RN}_s{s}" for s in a.seeds if (base / f"{RN}_s{s}" / "preds.npz").exists()]


def job_vindr_inf(a, device, which: str):
    """which='old': the three model sets that exist already; 'new': the retrained ResNet-50 (waits for phase 2)."""
    st = int(fin.tuned_params(a)["img_size"])
    for s in sorted({a.img_size, st}):
        rev.wait_vindr(a, s)
    if which == "old":
        groups = {f"tuned{st}": (fin.run_dirs(a, "tuned"), "convnext_tiny", st),
                  "stageA_convnext_tiny": (fin.run_dirs(a, "stage_a"), "convnext_tiny", a.img_size),
                  "resnet50_old": ([Path(a.src) / "runs" / f"{RN}_s{s}" for s in a.seeds], RN, a.img_size)}
    else:
        t = time.time()
        while time.time() - t < a.wait_hours * 3600:
            p1 = all(run_metrics(a, c, a.seeds[0]) is not None or (Path(a.out) / "errors" / f"rn_{c}_s{a.seeds[0]}.txt").exists()
                     for c in CONFIGS)
            if p1 and _phase2_finished(a):
                break
            time.sleep(30)
        groups = {"resnet50_new": (new_rn_dirs(a), RN, a.img_size)}
    for g, (dirs, enc, size) in groups.items():
        mm, _, _ = open_cache(rev.vprefix(a, size))
        for d in dirs:
            if not (d / "best_state.pt").exists():
                continue
            f = rev.pred_dir(a) / f"{g}_{d.name}.npy"
            if f.exists():
                continue
            t1 = time.time()
            model = fin.load_clf(d / "best_state.pt", enc, size, device)
            np.save(f, rev.predict_cache(model, mm, a.batch, device).astype(np.float32))
            log(f"vindr: {g} {d.name} ({(time.time() - t1) / 60:.1f} min)")
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None


def _phase2_finished(a) -> bool:
    c = best_config(a, wait=False)
    if not c:
        return True
    for s in a.seeds[1:]:
        done = run_metrics(a, c, s) is not None
        failed = (Path(a.out) / "errors" / f"rnbest_s{s}.txt").exists()
        if not (done or failed):
            return False
    return True


def job_list(a) -> list[str]:
    return [f"rn_{c}_s{a.seeds[0]}" for c in CONFIGS] + ["vindr_old"] + [f"rnbest_s{s}" for s in a.seeds[1:]] + ["vindr_new"]


def run_worker(a, device, order):
    out = Path(a.out)
    data = None
    for job in order:
        if not roe.claim(out, f"x10_{job}"):
            continue
        log(f"job {job} started")
        try:
            if job.startswith("rn_"):
                data = data or roe.prepare_data(a)
                cfg, s = job[3:].rsplit("_s", 1)
                job_train(a, data, device, cfg, int(s))
            elif job.startswith("rnbest_s"):
                data = data or roe.prepare_data(a)
                c = best_config(a, wait=True)
                if c is None:
                    raise RuntimeError("no phase-1 ResNet-50 run finished")
                log(f"chosen ResNet-50 recipe (validation): {c}")
                job_train(a, data, device, c, int(job.split("_s")[1]))
            elif job in ("vindr_old", "vindr_new"):
                job_vindr_inf(a, device, job.split("_")[1])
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


# ============================================================================== analyses
def vindr_probs(a, group: str, ok: np.ndarray) -> np.ndarray | None:
    fs = sorted(rev.pred_dir(a).glob(f"{group}_*.npy"))
    if not fs:
        return None
    return np.mean([sigmoid(np.load(f).astype(np.float32))[ok] for f in fs], 0)


def t32_resnet(a, out, yM, cols, ok, nih) -> pd.DataFrame:
    rows = []
    for s in a.seeds:
        f = Path(a.src) / "runs" / f"{RN}_s{s}" / "metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            rows.append({"part": "run", "recipe": "Stage A (AdamW 3e-4, 5 epochs, patience 2)", "seed": s,
                         "epochs_run": m.get("epochs_run"), "stopped_by": m.get("stopped_by"),
                         "best_val_macro_auroc": m.get("best_val_macro_auroc"), "test_macro_auroc": m.get("test_macro_auroc")})
    for c in CONFIGS:
        for s in a.seeds:
            m = run_metrics(a, c, s)
            if m:
                rows.append({"part": "run", "recipe": c, "seed": s, "epochs_run": m.get("epochs_run"),
                             "stopped_by": m.get("stopped_by"), "best_val_macro_auroc": m.get("best_val_macro_auroc"),
                             "test_macro_auroc": m.get("test_macro_auroc")})
    chosen = best_config(a, wait=False)
    old = [Path(a.src) / "runs" / f"{RN}_s{s}" for s in a.seeds if (Path(a.src) / "runs" / f"{RN}_s{s}" / "preds.npz").exists()]
    new = new_rn_dirs(a)
    cnx = fin.run_dirs(a, "stage_a")
    ens = {}
    for name, dirs in (("resnet50_old", old), ("resnet50_new", new), ("stageA_convnext_tiny", cnx)):
        if not dirs:
            continue
        z0 = np.load(dirs[0] / "preds.npz")
        pt = seeds_probs(dirs, "test").mean(0)
        pi = seeds_probs(dirs, "iu").mean(0)
        yt, yi = z0["test_y"].astype(int), z0["iu_y"].astype(int)
        names = list(z0["iu_label_names"])
        iu_auc = []
        for t, srcs in IU_FROM_NIH.items():
            mp = 20 if not a.max_images else 2
            if t in names and mp <= yi[:, names.index(t)].sum() <= len(yi) - mp:
                iu_auc.append(rev.auc1(yi[:, names.index(t)], pi[:, [NIH_LABELS.index(x) for x in srcs]].max(1)))
        pid = nih["patient_id"].to_numpy()[z0["test_rows"]]
        m, lo, hi = rev.macro_ci(yt, pt, pid, list(range(yt.shape[1])), a.n_boot)
        pv = vindr_probs(a, name, ok)
        r = {"part": "ensemble", "recipe": {"resnet50_old": "Stage A", "resnet50_new": chosen}.get(name, "Stage A"), "model": name,
             "n_seeds": len(dirs), "nih_test_macro_auroc": m, "nih_ci95_low": lo, "nih_ci95_high": hi,
             "iu_macro_auroc": float(np.mean(iu_auc)) if iu_auc else np.nan, "iu_n_labels": len(iu_auc)}
        if pv is not None:
            pm = vd.map_nih_scores(pv, NIH_LABELS)
            vm, vlo, vhi = rev.macro_ci(yM, pm, np.arange(len(yM)), cols, a.n_boot)
            r |= {"vindr_macro_auroc": vm, "vindr_ci95_low": vlo, "vindr_ci95_high": vhi}
        rows.append(r)
        ens[name] = (pt, yt, pid, z0["test_rows"], pv)
    for x, y in (("resnet50_new", "resnet50_old"), ("resnet50_new", "stageA_convnext_tiny")):
        if x in ens and y in ens:
            common, ix, iy = np.intersect1d(ens[x][3], ens[y][3], return_indices=True)
            if len(common) < len(ens[x][3]):
                log(f"T32: {x} and {y} share {len(common)} of {len(ens[x][3])} NIH test rows")
            if len(common) < 10:
                continue
            d = paired_macro_auc_diff(ens[x][1][ix], ens[x][0][ix], ens[y][0][iy], ens[x][2][ix], n_boot=a.n_boot, seed=5)
            r = {"part": "paired", "model": f"{x} - {y}", "nih_test_diff": d["diff"], "nih_diff_ci95_low": d["diff_ci95_low"],
                 "nih_diff_ci95_high": d["diff_ci95_high"]}
            if ens[x][4] is not None and ens[y][4] is not None:
                dv = paired_macro_auc_diff(yM, vd.map_nih_scores(ens[x][4], NIH_LABELS), vd.map_nih_scores(ens[y][4], NIH_LABELS),
                                           np.arange(len(yM)), n_boot=a.n_boot, seed=5, cols=cols)
                r |= {"vindr_diff": dv["diff"], "vindr_diff_ci95_low": dv["diff_ci95_low"], "vindr_diff_ci95_high": dv["diff_ci95_high"]}
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T32_resnet50_retrained.csv", index=False)
    return t


def t31_age(a, out, lab, hdr, ok) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = int(fin.tuned_params(a)["img_size"])
    votes = lab["votes"][ok]
    yM, names = vd.mapped_targets(votes, "majority")
    maj14 = (votes >= 2).astype(int)
    age = pd.to_numeric(hdr["age"], errors="coerce").to_numpy()
    band = np.full(len(age), "", dtype=object)
    for lab_, lo, hi in AGE_BANDS:
        band[(age >= lo) & (age < hi)] = lab_
    aged = band != ""
    cols_all = [j for j in range(len(names)) if all(10 <= yM[band == b_, j].sum() <= (band == b_).sum() - 10 for b_, _, _ in AGE_BANDS)]
    rows, prow = [], []
    for g in (f"tuned{st}", "stageA_convnext_tiny"):
        pv = vindr_probs(a, g, ok)
        if pv is None:
            continue
        pm = vd.map_nih_scores(pv, NIH_LABELS)
        # number of OTHER majority findings (of VinDr's 14), binned 0/1/2/3+
        for j in range(len(names)):
            c14 = vd.VINDR_CLASSES.index(names[j])
            k_other = np.minimum(maj14.sum(1) - maj14[:, c14], 3)
            for b_, _, _ in AGE_BANDS:
                sel = band == b_
                yj = yM[sel, j]
                if not (10 <= yj.sum() <= len(yj) - 10):
                    continue
                clean = sel & ((yM[:, j] == 1) | (maj14.sum(1) == 0))
                prow.append({"model": g, "finding": names[j], "band": b_, "n_images": int(sel.sum()), "n_pos": int(yj.sum()),
                             "auroc": rev.auc1(yj, pm[sel, j]), "auroc_clean_negatives": rev.auc1(yM[clean, j], pm[clean, j]),
                             "mean_other_findings_pos": float(k_other[sel][yj == 1].mean()),
                             "mean_other_findings_neg": float(k_other[sel][yj == 0].mean())})
        # macro over the findings valid in every band: plain, clean negatives, reweighted to pooled k_other
        for analysis in ("fixed findings", "clean negatives", "reweighted to pooled case mix"):
            for b_, _, _ in AGE_BANDS:
                sel = np.where(band == b_)[0]
                boots = list(patient_boot_weights(np.arange(len(sel)), a.n_boot, 11))
                vals, bvals = [], [[] for _ in boots]
                for j in cols_all:
                    c14 = vd.VINDR_CLASSES.index(names[j])
                    k_other = np.minimum(maj14.sum(1) - maj14[:, c14], 3)
                    yj, sj = yM[sel, j], pm[sel, j]
                    w = np.ones(len(sel))
                    if analysis == "clean negatives":
                        w = ((yj == 1) | (maj14[sel].sum(1) == 0)).astype(float)
                    elif analysis == "reweighted to pooled case mix":
                        for cls in (0, 1):
                            pool = k_other[aged & (yM[:, j] == cls)]
                            here = k_other[sel][yj == cls]
                            for k in range(4):
                                pk, hk = (pool == k).mean(), (here == k).mean()
                                w[(yj == cls) & (k_other[sel] == k)] = pk / hk if hk > 0 else 0.0
                    f = WeightedAUC(yj[:, None], sj[:, None])
                    vals.append(float(f(w)[0]))
                    for i, bw in enumerate(boots):
                        bvals[i].append(float(f(w * bw)[0]))
                bm = [np.nanmean(v) for v in bvals]
                rows.append({"model": g, "analysis": analysis, "band": b_, "n_images": int(len(sel)), "n_findings": len(cols_all),
                             "findings": "; ".join(names[j] for j in cols_all), "macro_auroc": float(np.nanmean(vals)),
                             "ci95_low": float(np.nanpercentile(bm, 2.5)), "ci95_high": float(np.nanpercentile(bm, 97.5)),
                             "any_mapped_finding_prevalence": float(yM[sel].any(1).mean())})
    t, tp = pd.DataFrame(rows), pd.DataFrame(prow)
    t.to_csv(out / "tables" / "T31_vindr_age_casemix.csv", index=False)
    tp.to_csv(out / "tables" / "T31b_vindr_age_per_finding.csv", index=False)
    return t, tp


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
    ap.add_argument("--target-deferral", type=float, default=0.2)
    ap.add_argument("--rn-patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--batch", type=int, default=128, help="inference batch")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only (NIH)")
    ap.add_argument("--max-vindr", type=int, default=None, help="smoke tests only (VinDr)")
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--time-budget-h", type=float, default=8.0)
    ap.add_argument("--wait-hours", type=float, default=7.0)
    ap.add_argument("--configs", nargs="*", default=None, help="smoke tests: subset of " + ", ".join(CONFIGS))
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--job-order", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.parallel_gpus, a.lr, a.epochs, a.patience = True, None, 5, 2
    if a.configs:
        for c in list(CONFIGS):
            if c not in a.configs:
                CONFIGS.pop(c)
    if a.t0:
        T0 = a.t0
    fin.T0 = rx.T0 = rev.T0 = roe.T0 = T0
    if a.worker_id is not None:
        WORKER = f"[gpu {a.worker_id}]"
        roe.WORKER = WORKER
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
    summary = {"errors": {}}
    for name, fn in (("T19e", lambda: t19e(a, nih, out)), ("T21e", lambda: t21e(a, out))):
        try:
            t = fn()
            summary[name] = t.round(4).to_dict("records")
            log(f"{name} done ({len(t)} rows)")
        except Exception as e:
            traceback.print_exc()
            summary["errors"][name] = repr(e)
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
    roe.prepare_data(a)
    n_gpu = torch.cuda.device_count()
    jobs = job_list(a)
    procs = spawn(argv, n_gpu, jobs) if n_gpu > 0 else []
    st = int(fin.tuned_params(a)["img_size"])
    sizes = sorted({a.img_size, st})
    if not all(rev.vindr_ready(a, s) for s in sizes):
        t = time.time()
        hdr = vd.build_dicom_cache([str(root / "train" / f"{i}.dicom") for i in ids], {s: rev.vprefix(a, s) for s in sizes},
                                   workers=a.cache_workers, log=log)
        hdr.to_csv(rev.cdir(a) / "headers.csv", index=False)
        summary["dicom_failed"] = int(hdr["error"].notna().sum()) if "error" in hdr else 0
        log(f"VinDr caches done in {(time.time() - t) / 60:.1f} min")
    if not procs:
        run_worker(a, device, jobs)
    summary["worker_exit_codes"] = [p.wait() for p in procs]
    summary["chosen_resnet50_recipe"] = best_config(a, wait=False)
    lab = rev.load_labels(a)
    ok = lab["ok"]
    yM, _ = vd.mapped_targets(lab["votes"][ok], "majority")
    cols = rev.valid_cols(yM, 20 if not a.max_vindr else 3)
    hdr = pd.read_csv(rev.cdir(a) / "headers.csv")[ok].reset_index(drop=True)
    for name, fn in (("T32", lambda: t32_resnet(a, out, yM, cols, ok, nih)), ("T31", lambda: t31_age(a, out, lab, hdr, ok)[0])):
        try:
            t = fn()
            summary[name] = t.round(4).to_dict("records")
            log(f"{name} done")
        except Exception as e:
            traceback.print_exc()
            summary["errors"][name] = repr(e)
    if (out / "errors").exists():
        summary["job_errors"] = {f.stem: f.read_text()[-600:] for f in (out / "errors").glob("*.txt")}
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_final_fixes.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
