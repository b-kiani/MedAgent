"""Notebook 08: additions after notebook 07.

A. Deferral under case-mix shift (CPU, uses the saved predictions of notebooks 01 and 04)
   A1. How many labelled deployment-site patients restore the guarantee: calibrate on n test patients, evaluate on
       the remaining test patients (T27a).
   A2. Label-shift reweighting without deployment labels: validation cases are reweighted by the ratio of test to
       validation frequency of their positive-finding count (0, 1, 2, 3+). The test frequencies are estimated from
       unlabelled test predictions by black-box shift estimation (confusion matrix inverted with non-negative least
       squares), or taken from the true test labels (oracle). The weighted risk is tested with the effective sample
       size, an approximation, not an exact guarantee (T27b).
   A3. Deferral scores compared: smallest threshold margin (ours), mean threshold margin, mean binary entropy,
       mean max-probability and seed disagreement. Risk-coverage area (AURC) with patient-bootstrap CIs, and the
       coverage that each score earns under the guarantee on test halves (T27c, F16).
B. Label efficiency of fine-tuning (GPU): ConvNeXt-T with the tuned hyperparameters at 224 px, fine-tuned on the
   same 1% and 10% patient draws as the frozen probes of notebook 07, compared draw by draw with those probes (T26,
   F15). The 100% reference is notebook 05's tuned 224 px model.

Research code; not for clinical use.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
from scipy.optimize import nnls
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_finalize as fin  # noqa: E402
import run_fm_benchmark as fmb  # noqa: E402
import run_hpo as hpo  # noqa: E402
import run_open_experiments as roe  # noqa: E402
from medagent_fm.agents.conformal import calibrate_selective, evaluate_selective, hb_pvalue  # noqa: E402
from medagent_fm.agents.evaluate import case_margin  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.cache import CachedCXR  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import NIH_LABELS, nih_label_matrix, sigmoid, style, youden_threshold  # noqa: E402
from medagent_fm.eval.metrics import paired_macro_auc_diff  # noqa: E402

T0 = time.time()
WORKER = ""
ENC = "convnext_tiny"
FRACS = (0.01, 0.1)


def log(*m):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *m, flush=True)


# ============================================================================== A. deferral
def model_preds(a, which: str) -> dict | None:
    dirs = fin.run_dirs(a, which)
    if not dirs:
        return None
    z0 = np.load(dirs[0] / "preds.npz")
    ps = {s: np.stack([sigmoid(np.load(d / "preds.npz")[f"{s}_logits"].astype(np.float32)) for d in dirs]) for s in ("val", "test")}
    return {"val_seeds": ps["val"], "test_seeds": ps["test"], "pv": ps["val"].mean(0), "pt": ps["test"].mean(0),
            "yv": z0["val_y"].astype(int), "yt": z0["test_y"].astype(int), "val_rows": z0["val_rows"], "test_rows": z0["test_rows"]}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def scores(p_seeds: np.ndarray, thr: np.ndarray) -> dict:
    """Confidence scores (higher = more confident = accepted first)."""
    p = p_seeds.mean(0)
    z = np.abs(_logit(p) - _logit(thr))
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ent = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
    return {"min threshold margin (ours)": z.min(1), "mean threshold margin": z.mean(1),
            "mean binary entropy": -ent.mean(1), "mean max-probability": np.maximum(p, 1 - p).mean(1),
            "seed disagreement": -p_seeds.std(0).mean(1)}


def aurc(score: np.ndarray, loss: np.ndarray, w: np.ndarray | None = None) -> float:
    o = np.argsort(-score, kind="stable")
    l = np.asarray(loss, float)[o]
    w = np.ones_like(l) if w is None else np.asarray(w, float)[o]
    cw = np.cumsum(w)
    # running risk of the accepted set; cases with bootstrap weight 0 at the front contribute nothing (no 0/0)
    run = np.divide(np.cumsum(w * l), cw, out=np.zeros_like(cw), where=cw > 0)
    return float(np.sum(w * run) / cw[-1])


def risk_at(score, loss, cov):
    k = max(1, int(round(cov * len(score))))
    return float(loss[np.argsort(-score, kind="stable")[:k]].mean())


def boot_weights(groups: np.ndarray, n: int, seed: int):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(groups, return_inverse=True)
    for _ in range(n):
        yield np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)


def kbin(y_or_hat: np.ndarray) -> np.ndarray:
    return np.minimum(y_or_hat.sum(1), 3).astype(int)


def bbse_prior(k_hat_val, k_val, k_hat_test, n_bins=4) -> np.ndarray:
    C = np.zeros((n_bins, n_bins))
    for j in range(n_bins):
        m = k_val == j
        if m.any():
            C[:, j] = np.bincount(k_hat_val[m], minlength=n_bins) / m.sum()
    mu = np.bincount(k_hat_test, minlength=n_bins) / len(k_hat_test)
    q, _ = nnls(C, mu)
    return q / q.sum() if q.sum() > 0 else np.full(n_bins, 1 / n_bins)


def calibrate_weighted(score, loss, w, alpha, delta=0.1, coverages=None) -> dict:
    """Weighted analogue of calibrate_selective: weighted risk, HB with the effective sample size (approximate)."""
    coverages = np.linspace(0.05, 1.0, 20) if coverages is None else np.asarray(coverages)
    o = np.argsort(-score, kind="stable")
    s, l, ww = score[o], loss[o], w[o]
    cw = np.cumsum(ww) / ww.sum()
    best = None
    for c in coverages:
        k = int(np.searchsorted(cw, c - 1e-12) + 1)
        k = min(max(k, 1), len(s))
        a_w = ww[:k]
        r = float((a_w * l[:k]).sum() / a_w.sum())
        n_eff = int(np.floor(a_w.sum() ** 2 / (a_w ** 2).sum()))
        if hb_pvalue(r, n_eff, alpha) <= delta / len(coverages) and (best is None or c > best[0]):
            best = (float(c), float(s[k - 1]))
    return {"lambda": best[1] if best else np.inf, "certified_coverage_cal": best[0] if best else 0.0}


def deferral_extras(a, nih: pd.DataFrame, out: Path) -> dict:
    pid_all = nih["patient_id"].to_numpy()
    size_t = int(fin.tuned_params(a)["img_size"])
    res = {"T27a": [], "T27b": [], "T27c": [], "T27b_priors": []}
    curves = {}
    for mname, which in (("stage_a", "stage_a"), (f"tuned{size_t}", "tuned")):
        P = model_preds(a, which)
        if P is None:
            continue
        pv, pt, yv, yt = P["pv"], P["pt"], P["yv"], P["yt"]
        pid_v, pid_t = pid_all[P["val_rows"]], pid_all[P["test_rows"]]
        thr = np.array([youden_threshold(yv[:, j], pv[:, j]) for j in range(yv.shape[1])])
        l_v, l_t = ((pv >= thr) != (yv == 1)).mean(1), ((pt >= thr) != (yt == 1)).mean(1)
        s_v, s_t = case_margin(pv, thr), case_margin(pt, thr)
        r_full = float(l_t.mean())
        uniq_t, uniq_v = np.unique(pid_t), np.unique(pid_v)
        # ---- A1: n labelled deployment patients
        for n_cal in a.n_cal_patients:
            if n_cal >= len(uniq_t) - 50:
                continue
            for off in a.a1_offsets:
                al = r_full - off
                rows = []
                for rep in range(a.n_splits):
                    rng = np.random.default_rng(5000 + rep)
                    cal = np.isin(pid_t, rng.choice(uniq_t, n_cal, replace=False))
                    c = calibrate_selective(s_t[cal], l_t[cal], al, delta=a.delta)
                    e = evaluate_selective(s_t[~cal], l_t[~cal], c["lambda"])
                    rows.append({"cov": e["coverage"], "viol": (e["coverage"] > 0) and (e["risk_accepted"] > al)})
                d = pd.DataFrame(rows)
                res["T27a"].append({"model": mname, "n_calibration_patients": n_cal,
                                    "target_offset": off, "alpha": round(al, 4), "violation_rate": float(d.viol.mean()),
                                    "coverage_mean": float(d["cov"].mean()), "coverage_p05": float(d["cov"].quantile(0.05)),
                                    "frac_splits_certified": float((d["cov"] > 0).mean())})
            log(f"A1 {mname} n={n_cal} done")
        # ---- A2: label-shift reweighting, no deployment labels
        kv, kt = kbin(yv), kbin(yt)
        khv, kht = kbin((pv >= thr).astype(int)), kbin((pt >= thr).astype(int))
        p_val = np.bincount(kv, minlength=4) / len(kv)
        q_hat, q_true = bbse_prior(khv, kv, kht), np.bincount(kt, minlength=4) / len(kt)
        res["T27b_priors"].append({"model": mname, **{f"val_k{j}": float(p_val[j]) for j in range(4)},
                                   **{f"test_true_k{j}": float(q_true[j]) for j in range(4)},
                                   **{f"test_bbse_k{j}": float(q_hat[j]) for j in range(4)}})
        for wname, q in (("unweighted", None), ("BBSE label-shift weights (no test labels)", q_hat),
                         ("oracle label-shift weights (true test label counts)", q_true)):
            w_all = np.ones(len(kv)) if q is None else (q / np.maximum(p_val, 1e-9))[kv]
            for off in a.a1_offsets:
                al = r_full - off
                rows = []
                for rep in range(a.n_splits):
                    rng = np.random.default_rng(1000 + rep)
                    cal = np.isin(pid_v, rng.choice(uniq_v, len(uniq_v) // 2, replace=False))
                    c = calibrate_weighted(s_v[cal], l_v[cal], w_all[cal], al, delta=a.delta)
                    e = evaluate_selective(s_t, l_t, c["lambda"])
                    rows.append({"cov": e["coverage"], "viol": (e["coverage"] > 0) and (e["risk_accepted"] > al)})
                d = pd.DataFrame(rows)
                res["T27b"].append({"model": mname, "weights": wname, "target_offset": off, "alpha": round(al, 4),
                                    "violation_rate": float(d.viol.mean()), "coverage_mean": float(d["cov"].mean()),
                                    "frac_splits_certified": float((d["cov"] > 0).mean()),
                                    "weighted_val_risk_full": float((w_all * l_v).sum() / w_all.sum()), "test_risk_full": r_full})
        log(f"A2 {mname} done")
        # ---- A3: deferral scores
        sc_t = scores(P["test_seeds"], thr)
        ref = sc_t["min threshold margin (ours)"]
        o_aurc = aurc(-l_t, l_t)  # oracle: accept lowest-loss cases first
        curves[mname] = {}
        for name, s in sc_t.items():
            boots = [aurc(s, l_t, w) - aurc(ref, l_t, w) for w in boot_weights(pid_t, a.n_boot, 7)]
            al = r_full - a.a3_offset
            covs, viol = [], []
            for rep in range(a.n_splits):
                rng = np.random.default_rng(1000 + rep)
                cal = np.isin(pid_t, rng.choice(uniq_t, len(uniq_t) // 2, replace=False))
                c = calibrate_selective(s[cal], l_t[cal], al, delta=a.delta)
                e = evaluate_selective(s[~cal], l_t[~cal], c["lambda"])
                covs.append(e["coverage"])
                viol.append((e["coverage"] > 0) and (e["risk_accepted"] > al))
            res["T27c"].append({"model": mname, "score": name, "aurc": aurc(s, l_t), "oracle_aurc": o_aurc,
                                "aurc_minus_ours": aurc(s, l_t) - aurc(ref, l_t),
                                "diff_ci95_low": float(np.percentile(boots, 2.5)), "diff_ci95_high": float(np.percentile(boots, 97.5)),
                                "risk_at_50pct": risk_at(s, l_t, 0.5), "risk_at_80pct": risk_at(s, l_t, 0.8), "risk_full": r_full,
                                "guarantee_alpha": round(al, 4), "guarantee_coverage_mean": float(np.mean(covs)),
                                "guarantee_violation_rate": float(np.mean(viol))})
            o = np.argsort(-s, kind="stable")
            cov = np.arange(1, len(o) + 1) / len(o)
            curves[mname][name] = (cov, np.cumsum(l_t[o]) / np.arange(1, len(o) + 1))
        o = np.argsort(l_t, kind="stable")
        curves[mname]["oracle (sorted by true loss)"] = (np.arange(1, len(o) + 1) / len(o), np.cumsum(l_t[o]) / np.arange(1, len(o) + 1))
        log(f"A3 {mname} done")
    for k in ("T27a", "T27b", "T27c", "T27b_priors"):
        pd.DataFrame(res[k]).to_csv(out / "tables" / f"{k}.csv", index=False)
    try:
        figure_scores(curves, out)
    except Exception:
        traceback.print_exc()
    return {k: pd.DataFrame(v).round(4).to_dict("records") for k, v in res.items()}


def figure_scores(curves: dict, out: Path):
    import matplotlib.pyplot as plt

    style()
    ms = list(curves)
    fig, axes = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.0), squeeze=False)
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, m in zip(axes[0], ms):
        for i, (name, (c, r)) in enumerate(curves[m].items()):
            step = max(1, len(c) // 400)
            ls = ":" if name.startswith("oracle") else "-"
            ax.plot(c[::step], r[::step], ls, color="0.3" if name.startswith("oracle") else cols[i % len(cols)],
                    lw=1.8 if "ours" in name else 1.1, label=name)
        ax.set_xlabel("coverage (share of cases accepted)")
        ax.set_ylabel("risk of accepted cases")
        ax.set_title(m, loc="left")
        ax.set_xlim(0.05, 1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.savefig(out / "figures" / "F16_deferral_scores.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ============================================================================== B. label efficiency
def job_ft(a, data, device, frac: float, d: int):
    out = Path(a.out)
    run_dir = out / "labeleff" / f"{ENC}_f{frac:g}_d{d}"
    if (run_dir / "preds.npz").exists():
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    nih = data["nih"]
    y = nih_label_matrix(nih["raw_labels"]).astype(np.float32)
    split = nih["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    tr = fmb.patient_subset(idx["train"], nih["patient_id"].to_numpy(), frac, seed=100 + d)  # same draws as the probes
    hp = dict(fin.tuned_params(a))
    hp["img_size"] = a.img_size
    spe = max(1, len(tr) // int(hp["batch_size"]))
    epochs = int(np.clip(math.ceil(a.ft_steps / spe), a.ft_min_epochs, a.ft_max_epochs))
    log(f"ft f{frac:g} d{d}: {len(tr)} images, {spe} steps/epoch, up to {epochs} epochs")
    hpo.T0, hpo.WORKER = T0, WORKER
    t = time.time()
    r = hpo.fit(a, ENC, hp, Path(data["nih_cache"]), tr, y[tr], idx["val"], y[idx["val"]], epochs, device, seed=d,
                deadline=T0 + a.time_budget_h * 3600, patience=a.ft_patience, save_to=run_dir / "best_state.pt")
    model = r.pop("model")
    sd = torch.load(run_dir / "best_state.pt", map_location=device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    iu = data["iu"]
    y_iu = iu[[f"y_{f}" for f in dp.FINDINGS]].to_numpy()
    mk = lambda pref, rows, n: DataLoader(CachedCXR(pref, rows, np.zeros((n, len(NIH_LABELS)), np.float32)),
                                          batch_size=128, shuffle=False, num_workers=a.workers)
    zv = hpo.predict(model, mk(Path(data["nih_cache"]), idx["val"], len(idx["val"])), device)
    zt = hpo.predict(model, mk(Path(data["nih_cache"]), idx["test"], len(idx["test"])), device)
    zi = hpo.predict(model, mk(Path(data["iu_cache"]), np.arange(len(iu)), len(iu)), device)
    np.savez_compressed(run_dir / "preds.npz", val_logits=zv.astype(np.float16), test_logits=zt.astype(np.float16),
                        iu_logits=zi.astype(np.float16), val_y=y[idx["val"]], test_y=y[idx["test"]], iu_y=y_iu.astype(np.int8),
                        iu_label_names=np.array(dp.FINDINGS), test_rows=idx["test"], val_rows=idx["val"], train_rows=tr)
    m = {"frac": frac, "draw": d, "n_train": int(len(tr)), "epochs_max": epochs, "epochs_run": len(r["history"]),
         "best_val_macro_auroc": r["best_val_auc"], "train_seconds": time.time() - t, "stopped_by": r["stopped_by"], **hp}
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    pd.DataFrame(r["history"]).to_csv(run_dir / "history.csv", index=False)
    log(f"ft f{frac:g} d{d} done: best val {r['best_val_auc']:.4f} ({(time.time() - t) / 60:.1f} min)")
    del model
    torch.cuda.empty_cache() if device.type == "cuda" else None


def label_efficiency(a, nih: pd.DataFrame, out: Path) -> pd.DataFrame:
    pid_all = nih["patient_id"].to_numpy()
    probe_dir = Path(a.probes) if a.probes else None
    rows = []
    ref_runs = sorted((Path(a.finalized) / "r224" / "runs_tuned").glob(f"{ENC}_s*/preds.npz")) if a.finalized else []
    for frac in (*FRACS, 1.0):
        draws = range(a.n_draws) if frac < 1 else range(1)
        for d in draws:
            if frac < 1:
                f = out / "labeleff" / f"{ENC}_f{frac:g}_d{d}" / "preds.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                p_ft, p_iu = sigmoid(z["test_logits"].astype(np.float32)), sigmoid(z["iu_logits"].astype(np.float32))
            else:
                if not ref_runs:
                    continue
                z = np.load(ref_runs[0])  # one seed, to match the single 100% probe
                p_ft, p_iu = sigmoid(z["test_logits"].astype(np.float32)), sigmoid(z["iu_logits"].astype(np.float32))
            yt = z["test_y"].astype(int)
            g = pid_all[z["test_rows"]]
            iu_names = [str(s) for s in z["iu_label_names"]]
            row = {"train_fraction": frac, "draw": d, "fine_tuned_test_macro_auroc": np.nan,
                   "fine_tuned_iu_macro_auroc": fmb.iu_macro_from(p_iu, z["iu_y"], iu_names)}
            for probe in a.compare_probes:
                pf = probe_dir / f"{probe}_f{frac:g}_d{d}.npz" if probe_dir else None
                if pf is None or not pf.exists():
                    continue
                pp = np.load(pf)["test_p"].astype(np.float32)
                r = paired_macro_auc_diff(yt, p_ft, pp, g, n_boot=a.n_boot, seed=d)
                row["fine_tuned_test_macro_auroc"] = r["auc_a"]
                row[f"{probe}_test_macro_auroc"] = r["auc_b"]
                row[f"ft_minus_{probe}"] = r["diff"]
                row[f"ft_minus_{probe}_ci95_low"] = r["diff_ci95_low"]
                row[f"ft_minus_{probe}_ci95_high"] = r["diff_ci95_high"]
            if np.isnan(row["fine_tuned_test_macro_auroc"]):
                from medagent_fm.eval.analysis import macro_auc
                row["fine_tuned_test_macro_auroc"] = macro_auc(yt, p_ft)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "T26a_label_efficiency_runs.csv", index=False)
    num = [c for c in t.columns if c not in ("train_fraction", "draw")]
    s = t.groupby("train_fraction")[num].agg(["mean", "std"])
    s.columns = [f"{c}_{k}" for c, k in s.columns]
    s.insert(0, "n_draws", t.groupby("train_fraction").size())
    s.reset_index().to_csv(out / "tables" / "T26_label_efficiency.csv", index=False)
    try:
        figure_label_eff(s.reset_index(), out, a.compare_probes)
    except Exception:
        traceback.print_exc()
    return s.reset_index()


def figure_label_eff(s: pd.DataFrame, out: Path, probes):
    import matplotlib.pyplot as plt

    style()
    nice = {"biomedclip": "BiomedCLIP probe", "dinov2_vitb14": "DINOv2 probe", "imagenet_convnext_tiny": "ImageNet ConvNeXt-T probe",
            "rad_dino": "RAD-DINO probe*", "xrv_chex": "XRV CheXpert probe", "clip_vitb16": "CLIP probe", "xrv_mimic": "XRV MIMIC probe"}
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    x = s["train_fraction"].to_numpy() * 100
    ax.errorbar(x, s["fine_tuned_test_macro_auroc_mean"], yerr=s["fine_tuned_test_macro_auroc_std"].fillna(0), marker="o",
                lw=2, capsize=2, color="k", label="ConvNeXt-T fine-tuned (all layers)")
    for p in probes:
        c = f"{p}_test_macro_auroc_mean"
        if c in s:
            ax.errorbar(x, s[c], yerr=s[f"{p}_test_macro_auroc_std"].fillna(0), marker="s", lw=1, capsize=2, ls="--",
                        label=nice.get(p, p))
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1%", "10%", "100%"])
    ax.set_xlabel("training labels used")
    ax.set_ylabel("macro AUROC, NIH official test list")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "F15_label_efficiency.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ============================================================================== workers and main
def ft_jobs(a) -> list[str]:
    return [f"ft_{f:g}_{d}" for f in FRACS for d in range(a.n_draws)]


def run_worker(a, data, device, order: list[str]):
    out = Path(a.out)
    for job in order:
        if not roe.claim(out, f"x8_{job}"):
            continue
        try:
            _, f, d = job.split("_")
            job_ft(a, data, device, float(f), int(d))
        except Exception as e:
            log(f"job {job} FAILED {e!r}")
            traceback.print_exc()
            (out / "errors").mkdir(exist_ok=True)
            (out / "errors" / f"{job}.txt").write_text(traceback.format_exc())


def spawn(argv, n_gpu: int, jobs: list[str]):
    procs = []
    base = list(argv) if argv is not None else sys.argv[1:]
    for k in range(max(1, n_gpu)):
        env = dict(os.environ)
        if n_gpu > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(k)
        order = jobs if k % 2 == 0 else jobs[::-1]
        cmd = [sys.executable, str(Path(__file__).resolve()), *base, "--phase", "worker", "--worker-id", str(k),
               "--t0", repr(T0), "--job-order", ",".join(order)]
        procs.append(subprocess.Popen(cmd, env=env))
    return procs


def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="nb01 results")
    ap.add_argument("--tuned", required=True, help="nb04 results")
    ap.add_argument("--finalized", default=None, help="nb05 results (r224 reference runs)")
    ap.add_argument("--probes", default=None, help="nb07 fm/probes folder")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--n-draws", type=int, default=3)
    ap.add_argument("--ft-steps", type=int, default=2500, help="target optimiser steps for the 1%% and 10%% fine-tunes")
    ap.add_argument("--ft-min-epochs", type=int, default=5)
    ap.add_argument("--ft-max-epochs", type=int, default=100)
    ap.add_argument("--ft-patience", type=int, default=6)
    ap.add_argument("--compare-probes", nargs="+", default=["biomedclip", "dinov2_vitb14", "imagenet_convnext_tiny", "rad_dino"])
    ap.add_argument("--n-cal-patients", nargs="+", type=int, default=[25, 50, 100, 200, 400, 800, 1400])
    ap.add_argument("--a1-offsets", nargs="+", type=float, default=[0.01, 0.02])
    ap.add_argument("--a3-offset", type=float, default=0.02)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--time-budget-h", type=float, default=11.0)
    ap.add_argument("--pos-weight-cap", type=float, default=30.0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--skip-ft", action="store_true")
    ap.add_argument("--skip-deferral", action="store_true")
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--job-order", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.t0:
        T0 = a.t0
    fin.T0 = T0
    if a.worker_id is not None:
        WORKER = f"[gpu {a.worker_id}]"
    out = Path(a.out)
    for d in ("tables", "figures", "manifests"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if a.phase is None:
        for f in (Path(a.src) / "manifests").glob("*_manifest.*"):
            if not (out / "manifests" / f.name).exists():
                shutil.copy2(f, out / "manifests" / f.name)
            relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {"errors": {}}
    if a.phase == "worker":
        data = roe.prepare_data(a)
        run_worker(a, data, device, a.job_order.split(","))
        return
    procs = []
    if not a.skip_ft:
        data = roe.prepare_data(a)  # builds the 224 px caches once, before the workers start
        n_gpu = torch.cuda.device_count()
        procs = spawn(argv, n_gpu, ft_jobs(a)) if n_gpu > 0 else []
        if not procs:
            run_worker(a, data, device, ft_jobs(a))
    nih = roe.read_table(next((out / "manifests").glob("nih_manifest.*")))
    nih = nih[nih["image_path"].notna()].reset_index(drop=True)
    if not a.skip_deferral:
        try:
            summary.update(deferral_extras(a, nih, out))
        except Exception as e:
            traceback.print_exc()
            summary["errors"]["deferral"] = repr(e)
    summary["worker_exit_codes"] = [p.wait() for p in procs]
    if not a.skip_ft:
        try:
            summary["T26"] = label_efficiency(a, nih, out).round(4).to_dict("records")
        except Exception as e:
            traceback.print_exc()
            summary["errors"]["label_efficiency"] = repr(e)
    if (out / "errors").exists():
        summary["job_errors"] = {f.stem: f.read_text()[-600:] for f in (out / "errors").glob("*.txt")}
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_extras.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
