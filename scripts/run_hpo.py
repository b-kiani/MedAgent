#!/usr/bin/env python
"""Notebook 04 (Stage C): Bayesian hyperparameter search for the best Stage-A encoder, then a 3-seed
retrain of the best setting on the full training split and a comparison with the Stage-A model.

    python scripts/run_hpo.py --src <notebook-01 output>/results

Search  Optuna TPE (multivariate) + median pruner, --n-trials trials on a fixed --subset-image random subset
        of the NIH training split, each trained for --trial-epochs epochs and scored by validation macro-AUROC
        (full validation split). Search space (configs/experiments_phase1.yaml, stage_c): lr, weight decay,
        batch size, image size, loss (BCE or class-weighted BCE). The Stage-A setting is enqueued as trial 0,
        so the tuned setting is compared with the default under the same protocol.
Retrain The best setting, full training split, seeds --seeds, same epoch budget and early stopping as Stage A.
Compare Tuned vs Stage-A ensembles on the NIH test split (patient-level paired bootstrap, DeLong per finding
        + Holm) and on the IU external set.

One Optuna worker process per GPU shares a SQLite study; the parent builds caches, spawns workers, retrains
and analyses. A time budget stops the search early enough for the retrain to finish inside Kaggle's 12 h.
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
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_open_experiments as roe  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.data.cache import CachedCXR, build_cache, gpu_prep  # noqa: E402
from medagent_fm.eval.analysis import IU_FROM_NIH, NIH_LABELS, macro_auc, nih_label_matrix, sigmoid, style  # noqa: E402
from medagent_fm.eval.metrics import delong_test, expected_calibration_error, holm_bonferroni, paired_macro_auc_diff  # noqa: E402
from medagent_fm.models.classifier import ImageClassifier  # noqa: E402
from medagent_fm.utils.repro import seed_everything  # noqa: E402

T0 = time.time()
WORKER = ""
MICRO_CAP = {224: 128, 256: 96, 320: 64, 384: 48}  # largest per-step batch on a 16 GB T4 (fp16); larger batches accumulate
STAGE_A_DEFAULT = {"lr": 2e-4, "weight_decay": 1e-4, "batch_size": 64, "img_size": 224, "loss": "bce"}


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *a, flush=True)


# ------------------------------------------------------------------------------------ data
def caches(a, data, size: int, rows: np.ndarray, tag: str) -> Path:
    """uint8 cache of the given NIH rows at `size` (position k in the cache = rows[k])."""
    pref = Path(a.cache_dir) / f"nih_{size}_{tag}"
    meta = Path(str(pref) + "_meta.json")
    if not (meta.exists() and json.loads(meta.read_text())["n"] == len(rows)):
        log(f"caching {len(rows)} NIH images at {size}px ({tag})")
        m = build_cache(data["nih"]["image_path"].to_numpy()[rows].tolist(), pref, size=size, workers=a.cache_workers)
        log(f"cache {tag}@{size} done, failed={m['failed']}")
    return pref


def iu_cache(a, data, size: int) -> Path:
    pref = Path(a.cache_dir) / f"iu_{size}"
    meta = Path(str(pref) + "_meta.json")
    if not (meta.exists() and json.loads(meta.read_text())["n"] == len(data["iu"])):
        build_cache(data["iu"]["image_path"].tolist(), pref, size=size, workers=a.cache_workers)
    return pref


def free_gb(path: str) -> float:
    Path(path).mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


# ------------------------------------------------------------------------------------ training
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    amp = device.type == "cuda"
    for xb, _, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            x = gpu_prep(xb.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def fit(a, enc: str, hp: dict, cache_pref: Path, tr_rows, y_tr, va_rows, y_va, epochs: int, device, seed: int,
        on_epoch=None, deadline: float | None = None, patience: int | None = None, save_to: Path | None = None) -> dict:
    """Train one model; returns best validation macro-AUROC, history and (if save_to) the best weights file."""
    seed_everything(seed, deterministic=False)
    torch.backends.cudnn.benchmark = True
    amp = device.type == "cuda"
    size, bs = int(hp["img_size"]), int(hp["batch_size"])
    micro = min(bs, MICRO_CAP.get(size, 64) if amp else bs)
    accum = max(1, bs // micro)
    mk = lambda rows, y, sh: DataLoader(CachedCXR(cache_pref, rows, y), batch_size=micro, shuffle=sh, drop_last=sh,
                                        num_workers=a.workers, pin_memory=amp, persistent_workers=sh and a.workers > 0)
    tr, va = mk(tr_rows, y_tr, True), mk(va_rows, y_va, False)
    model = ImageClassifier(enc, y_tr.shape[1], pretrained=not a.no_pretrained, img_size=size)
    model = model.to(memory_format=torch.channels_last).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    steps = max(50, epochs * (len(tr) // accum))  # OneCycle needs non-empty warm-up/anneal phases
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)
    if hp["loss"] == "weighted_bce":
        pos = y_tr.sum(0)
        pw = np.clip((len(y_tr) - pos) / np.maximum(pos, 1), 1.0, a.pos_weight_cap)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(pw, dtype=torch.float32, device=device))
    else:
        crit = nn.BCEWithLogitsLoss()
    best, bad, hist, stop = -1.0, 0, [], None
    for ep in range(epochs):
        model.train()
        t0, losses, k = time.time(), [], 0
        opt.zero_grad(set_to_none=True)
        for xb, yb, _ in tr:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                x = gpu_prep(xb, augment=True).contiguous(memory_format=torch.channels_last)
                loss = crit(model(x).float(), yb) / accum
            scaler.scale(loss).backward()
            k += 1
            if k % accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched.last_epoch < steps - 1:
                    sched.step()
            losses.append(loss.item() * accum)
        auc = macro_auc(y_va, sigmoid(predict(model, va, device)))
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_macro_auroc": auc, "epoch_seconds": time.time() - t0})
        log(f"{enc} {hp} ep{ep}: val macro-AUROC {auc:.4f} ({time.time() - t0:.0f}s)")
        if auc > best:
            best, bad = auc, 0
            if save_to is not None:
                torch.save({k2: v.half() if v.is_floating_point() else v for k2, v in model.state_dict().items()}, save_to)
        else:
            bad += 1
        if on_epoch is not None:
            on_epoch(ep, auc)  # may raise optuna.TrialPruned
        if patience is not None and bad >= patience:
            stop = "early stopping"
            break
        if deadline is not None and ep < epochs - 1 and time.time() + 1.1 * hist[-1]["epoch_seconds"] + 600 > deadline:
            stop = "deadline"
            break
    res = {"best_val_auc": best, "history": hist, "stopped_by": stop or "max_epochs", "micro_batch": micro, "accum": accum}
    if save_to is not None:
        res["model"] = model
    else:
        del model
    del opt
    torch.cuda.empty_cache() if amp else None
    return res


# ------------------------------------------------------------------------------------ search
def storage_url(out: Path) -> str:
    return f"sqlite:///{(out / 'hpo' / 'optuna.db').resolve()}"


def make_study(a, out: Path):
    """Shared study; each worker gets its own sampler seed so parallel workers do not propose identical trials."""
    import optuna

    (out / "hpo").mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(storage_url(out), engine_kwargs={"connect_args": {"timeout": 120}})
    return optuna.create_study(study_name="stage_c", storage=storage, direction="maximize", load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(seed=a.hpo_seed + 1000 * (a.worker_id or 0), multivariate=True, n_startup_trials=a.n_startup),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=a.n_startup, n_warmup_steps=1))


def run_search_worker(a, data, device, plan: dict):
    import optuna
    from optuna.study import MaxTrialsCallback
    from optuna.trial import TrialState

    out = Path(a.out)
    study = make_study(a, out)
    deadline = T0 + a.search_budget_h * 3600

    def objective(trial):
        hp = {"lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
              "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
              "batch_size": trial.suggest_categorical("batch_size", a.batch_sizes),
              "img_size": trial.suggest_categorical("img_size", a.sizes),
              "loss": trial.suggest_categorical("loss", ["bce", "weighted_bce"])}
        left = deadline - time.time()
        durs = [t.user_attrs["seconds"] for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
                if t.params.get("img_size") == hp["img_size"] and "seconds" in t.user_attrs]
        est = float(np.median(durs)) if durs else 0.0
        if left < max(est, 300):
            study.stop()
            raise optuna.TrialPruned(f"search time budget reached ({left / 60:.0f} min left)")
        p = plan["sizes"][str(hp["img_size"])]
        t = time.time()

        def report(ep, auc):
            trial.report(auc, ep)
            if trial.should_prune():
                trial.set_user_attr("epochs_run", ep + 1)
                trial.set_user_attr("seconds", time.time() - t)
                raise optuna.TrialPruned()

        try:
            r = fit(a, a.encoder, hp, Path(p["cache"]), np.array(p["train"]), plan["y_train"], np.array(p["val"]),
                    plan["y_val"], a.trial_epochs, device, seed=a.hpo_seed, on_epoch=report)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            trial.set_user_attr("oom", True)
            raise optuna.TrialPruned("out of memory")
        trial.set_user_attr("epochs_run", len(r["history"]))
        trial.set_user_attr("seconds", time.time() - t)
        trial.set_user_attr("history", [h["val_macro_auroc"] for h in r["history"]])
        return r["best_val_auc"]

    study.optimize(objective, n_trials=None, timeout=max(60, deadline - time.time()), gc_after_trial=True,
                   callbacks=[MaxTrialsCallback(a.n_trials, states=(TrialState.COMPLETE, TrialState.PRUNED))])


# ------------------------------------------------------------------------------------ retrain
def run_final_worker(a, data, device, plan: dict):
    out = Path(a.out)
    hp = plan["best_params"]
    nih = data["nih"]
    y = nih_label_matrix(nih["raw_labels"]).astype(np.float32)
    split = nih["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    cache_pref = Path(plan["final_cache"])
    iu = data["iu"]
    y_iu = iu[[f"y_{f}" for f in dp.FINDINGS]].to_numpy()
    deadline = T0 + a.time_budget_h * 3600
    for seed in a.seeds:
        job = f"final_{a.encoder}_s{seed}"
        if not roe.claim(out, job):
            continue
        run_dir = out / "runs_tuned" / f"{a.encoder}_s{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        est = plan.get("final_epoch_seconds", 0) * 2 + 900
        if time.time() + est > deadline:
            log(f"time budget: skipping {job} (needs ~{est / 60:.0f} min)")
            (run_dir / "skipped.txt").write_text("time budget")
            continue
        t = time.time()
        r = fit(a, a.encoder, hp, cache_pref, idx["train"], y[idx["train"]], idx["val"], y[idx["val"]], a.final_epochs,
                device, seed=seed, deadline=deadline, patience=a.final_patience, save_to=run_dir / "best_state.pt")
        model = r.pop("model")
        sd = torch.load(run_dir / "best_state.pt", map_location=device)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        mk = lambda pref, rows, n: DataLoader(CachedCXR(pref, rows, np.zeros((n, len(NIH_LABELS)), np.float32)),
                                              batch_size=128, shuffle=False, num_workers=a.workers)
        zv = predict(model, mk(cache_pref, idx["val"], len(idx["val"])), device)
        zt = predict(model, mk(cache_pref, idx["test"], len(idx["test"])), device)
        zi = predict(model, mk(Path(plan["final_iu_cache"]), np.arange(len(iu)), len(iu)), device)
        np.savez_compressed(run_dir / "preds.npz", val_logits=zv.astype(np.float16), test_logits=zt.astype(np.float16),
                            iu_logits=zi.astype(np.float16), val_y=y[idx["val"]], test_y=y[idx["test"]],
                            iu_y=y_iu.astype(np.int8), iu_label_names=np.array(dp.FINDINGS), test_rows=idx["test"],
                            val_rows=idx["val"], labels=np.array(NIH_LABELS))
        pd.DataFrame(r["history"]).to_csv(run_dir / "history.csv", index=False)
        m = {"encoder": a.encoder, "seed": seed, **hp, "epochs_max": a.final_epochs, "epochs_run": len(r["history"]),
             "best_val_macro_auroc": r["best_val_auc"], "test_macro_auroc": macro_auc(y[idx["test"]].astype(int), sigmoid(zt)),
             "train_seconds": time.time() - t, "stopped_by": r["stopped_by"], "micro_batch": r["micro_batch"], "accum": r["accum"]}
        (run_dir / "metrics.json").write_text(json.dumps(m, indent=2))
        log(f"done {job}: test macro-AUROC {m['test_macro_auroc']:.4f} ({m['train_seconds'] / 60:.1f} min)")
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None


# ------------------------------------------------------------------------------------ analysis
def iu_macro(p_iu, y_iu, names) -> float:
    from sklearn.metrics import roc_auc_score

    aucs = []
    for tgt, srcs in IU_FROM_NIH.items():
        if tgt not in names:
            continue
        yj = y_iu[:, names.index(tgt)].astype(int)
        if yj.sum() < 20 or (len(yj) - yj.sum()) < 20:
            continue
        aucs.append(roc_auc_score(yj, p_iu[:, [NIH_LABELS.index(s) for s in srcs]].max(1)))
    return float(np.mean(aucs)) if aucs else float("nan")


def analyse(a, data, out: Path, plan: dict) -> dict:
    import optuna

    res = {}
    study = make_study(a, out)
    tr = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    tr.to_csv(out / "tables" / "T14a_hpo_trials.csv", index=False)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    res["n_trials"] = {s.name: sum(t.state == s for t in study.trials) for s in optuna.trial.TrialState}
    if done:
        best = max(done, key=lambda t: t.value)
        base = [t for t in done if t.number == 0]
        res["best_trial"] = {"number": best.number, "value": best.value, "params": best.params}
        res["stage_a_default_trial"] = {"value": base[0].value, "params": base[0].params} if base else None
    try:
        imp = optuna.importance.get_param_importances(study)
        pd.Series(imp, name="importance").to_csv(out / "tables" / "T14b_param_importance.csv")
        res["param_importance"] = imp
    except Exception as e:
        log(f"param importance failed: {e!r}")
        imp = {}
    nih = data["nih"]
    tuned = sorted((out / "runs_tuned").glob(f"{a.encoder}_s*/preds.npz"))
    stage_a = sorted((Path(a.src) / "runs").glob(f"{a.encoder}_s*/preds.npz"))
    if tuned and stage_a:
        zt = [np.load(f) for f in tuned]
        za = [np.load(f) for f in stage_a]
        y = za[0]["test_y"].astype(int)
        if not np.array_equal(zt[0]["test_rows"], za[0]["test_rows"]):
            raise RuntimeError("tuned and Stage-A test rows differ")
        pid = nih["patient_id"].to_numpy()[za[0]["test_rows"]]
        pt = np.mean([sigmoid(z["test_logits"].astype(np.float32)) for z in zt], 0)
        pa = np.mean([sigmoid(z["test_logits"].astype(np.float32)) for z in za], 0)
        d = paired_macro_auc_diff(y, pt, pa, pid, n_boot=a.n_boot, seed=5)
        names = list(za[0]["iu_label_names"])
        it = np.mean([sigmoid(z["iu_logits"].astype(np.float32)) for z in zt], 0)
        ia = np.mean([sigmoid(z["iu_logits"].astype(np.float32)) for z in za], 0)
        row = {"comparison": f"tuned {a.encoder} vs Stage-A {a.encoder} (seed ensembles)",
               "n_seeds_tuned": len(zt), "n_seeds_stage_a": len(za),
               "tuned_seed_mean_auc": float(np.mean([macro_auc(y, sigmoid(z["test_logits"].astype(np.float32))) for z in zt])),
               "stage_a_seed_mean_auc": float(np.mean([macro_auc(y, sigmoid(z["test_logits"].astype(np.float32))) for z in za])),
               "tuned_ensemble_auc": d["auc_a"], "tuned_ci95_low": d["a_ci95_low"], "tuned_ci95_high": d["a_ci95_high"],
               "stage_a_ensemble_auc": d["auc_b"], "diff": d["diff"], "diff_ci95_low": d["diff_ci95_low"],
               "diff_ci95_high": d["diff_ci95_high"], "p_boot": d["p_boot"],
               "tuned_iu_macro_auc": iu_macro(it, zt[0]["iu_y"], names), "stage_a_iu_macro_auc": iu_macro(ia, za[0]["iu_y"], names),
               "tuned_macro_ece": float(np.mean([expected_calibration_error(y[:, j], pt[:, j]) for j in range(y.shape[1])])),
               "stage_a_macro_ece": float(np.mean([expected_calibration_error(y[:, j], pa[:, j]) for j in range(y.shape[1])]))}
        pd.DataFrame([row]).to_csv(out / "tables" / "T14c_tuned_vs_stage_a.csv", index=False)
        res["tuned_vs_stage_a"] = row
        pv, rows = {}, []
        for j, lab in enumerate(NIH_LABELS):
            r = delong_test(y[:, j], pt[:, j], pa[:, j])
            pv[lab] = r["p_value"]
            rows.append({"label": lab, **r})
        rej = holm_bonferroni(pv)
        dl = pd.DataFrame(rows)
        dl["holm_significant"] = dl.label.map(rej)
        dl.to_csv(out / "tables" / "T14d_delong_tuned_vs_stage_a.csv", index=False)
        res["delong_significant_after_holm"] = int(dl.holm_significant.sum())
    try:
        fig_hpo(study, imp, out)
    except Exception as e:
        log(f"F9 failed: {e!r}")
    return res


def fig_hpo(study, imp: dict, out: Path):
    import matplotlib
    import optuna

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    tr = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.45, "width_ratios": [1.4, 1]})
    ax = axes[0]
    comp = [t for t in tr if t.state == optuna.trial.TrialState.COMPLETE]
    pr = [t for t in tr if t.state == optuna.trial.TrialState.PRUNED and t.intermediate_values]
    ax.scatter([t.number for t in comp], [t.value for t in comp], s=14, color="#4C72B0", label="completed", zorder=3)
    ax.scatter([t.number for t in pr], [max(t.intermediate_values.values()) for t in pr], s=14, facecolors="none",
               edgecolors="#8C8C8C", label="pruned (best epoch so far)", zorder=2)
    if comp:
        order = sorted(comp, key=lambda t: t.number)
        best = np.maximum.accumulate([t.value for t in order])
        ax.step([t.number for t in order], best, where="post", color="#C44E52", lw=1.2, label="best so far")
        base = [t for t in comp if t.number == 0]
        if base:
            ax.axhline(base[0].value, color="black", lw=0.6, ls=":", label="Stage-A setting (trial 0)")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation macro-AUROC")
    ax.set_title("Search history")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    ax = axes[1]
    if imp:
        k = list(imp)[::-1]
        ax.barh(range(len(k)), [imp[x] for x in k], color="#4C72B0")
        nice = {"lr": "learning rate", "img_size": "image size", "weight_decay": "weight decay", "batch_size": "batch size"}
        ax.set_yticks(range(len(k)), [nice.get(x, x.replace("_", " ")) for x in k])
        ax.set_xlabel("fANOVA importance")
        ax.set_title("Which settings mattered")
    else:
        ax.axis("off")
    fig.savefig(out / "figures" / "F9_hpo.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------ main
def spawn(a, phase: str, n_workers: int, n_gpu: int, argv) -> list[int]:
    base = list(argv) if argv is not None else sys.argv[1:]
    procs = []
    for k in range(n_workers):
        env = dict(os.environ)
        if n_gpu > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(k)
        cmd = [sys.executable, str(Path(__file__).resolve()), *base, "--phase", phase, "--worker-id", str(k), "--t0", repr(T0)]
        procs.append(subprocess.Popen(cmd, env=env))
        if phase == "search":
            time.sleep(5)  # stagger: the first worker creates the study schema
    return [p.wait() for p in procs]


def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="results folder of the finished Stage-A run (read-only)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--encoder", default="convnext_tiny")
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--n-startup", type=int, default=8, help="random trials before TPE; pruning starts after these")
    ap.add_argument("--subset", type=int, default=20000, help="training images per trial")
    ap.add_argument("--trial-epochs", type=int, default=4)
    ap.add_argument("--sizes", nargs="+", type=int, default=[224, 320])
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 64, 128])
    ap.add_argument("--pos-weight-cap", type=float, default=30.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--final-epochs", type=int, default=5)
    ap.add_argument("--final-patience", type=int, default=2)
    ap.add_argument("--hpo-seed", type=int, default=0)
    ap.add_argument("--search-budget-h", type=float, default=5.0, help="search stops this long after start")
    ap.add_argument("--time-budget-h", type=float, default=10.8, help="retraining must finish by then")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only; must match the source run")
    ap.add_argument("--img-size", type=int, default=224, help=argparse.SUPPRESS)  # base cache for prepare_data
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--force-workers", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.t0 is not None:
        T0 = a.t0
    if a.worker_id is not None:
        WORKER = f"[gpu {a.worker_id}]"
    out, src = Path(a.out), Path(a.src)
    for d in ("tables", "figures", "manifests", "hpo"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for f in (src / "manifests").glob("*_manifest.*"):
        if not (out / "manifests" / f.name).exists():
            shutil.copy2(f, out / "manifests" / f.name)
        relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = roe.prepare_data(a)  # manifests + the 224 px caches used by Stage A
    plan_f = out / "hpo" / "plan.json"
    if a.phase == "search":
        p = json.loads(plan_f.read_text())
        p["y_train"], p["y_val"] = np.load(out / "hpo" / "y_train.npy"), np.load(out / "hpo" / "y_val.npy")
        run_search_worker(a, data, device, p)
        return
    if a.phase == "final":
        run_final_worker(a, data, device, json.loads(plan_f.read_text()))
        return

    log("device", device, "gpus", torch.cuda.device_count(), "| free disk in cache dir", f"{free_gb(a.cache_dir):.0f} GB")
    nih = data["nih"]
    y = nih_label_matrix(nih["raw_labels"]).astype(np.float32)
    split = nih["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    sub = np.sort(np.random.default_rng(a.hpo_seed).choice(idx["train"], min(a.subset, len(idx["train"])), replace=False))
    np.save(out / "hpo" / "y_train.npy", y[sub])
    np.save(out / "hpo" / "y_val.npy", y[idx["val"]])
    plan = {"subset_size": int(len(sub)), "sizes": {}}
    for s in a.sizes:
        if s == a.img_size:  # the full Stage-A cache already holds every image at this size
            plan["sizes"][str(s)] = {"cache": str(data["nih_cache"]), "train": sub.tolist(), "val": idx["val"].tolist()}
        else:
            rows = np.concatenate([sub, idx["val"]])
            pref = caches(a, data, s, rows, "hpo")
            plan["sizes"][str(s)] = {"cache": str(pref), "train": list(range(len(sub))), "val": list(range(len(sub), len(rows)))}
    plan_f.write_text(json.dumps(plan))
    n_gpu = torch.cuda.device_count()
    n_workers = a.force_workers or max(1, n_gpu)
    status = {}
    log(f"search: {a.n_trials} trials on {len(sub)} training images, {n_workers} worker(s); Stage-A setting enqueued as trial 0")
    study = make_study(a, out)
    if not study.trials:  # Stage-A setting as trial 0 (batch: nearest searched value to Stage A's 96)
        base = dict(STAGE_A_DEFAULT)
        base["batch_size"] = min(a.batch_sizes, key=lambda b: abs(b - 96))
        base["img_size"] = a.img_size if a.img_size in a.sizes else a.sizes[0]
        study.enqueue_trial(base)
        plan["stage_a_trial0"] = base
        plan_f.write_text(json.dumps(plan))
    status["search_exit_codes"] = spawn(a, "search", n_workers, n_gpu, argv)
    import optuna

    study = make_study(a, out)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise SystemExit("no completed trial")
    best = max(done, key=lambda t: t.value)
    log(f"search done: best trial {best.number} val macro-AUROC {best.value:.4f} {best.params}")
    try:  # a failure here must not lose the search results, which are analysed below either way
        plan["best_params"] = dict(best.params)
        size = int(best.params["img_size"])
        per_ep = [t.user_attrs.get("seconds", 0) / max(1, t.user_attrs.get("epochs_run", 1)) for t in done if t.params["img_size"] == size]
        plan["final_epoch_seconds"] = float(np.median(per_ep)) * len(idx["train"]) / max(1, len(sub)) if per_ep else 0.0
        if size == a.img_size:
            plan["final_cache"], plan["final_iu_cache"] = str(data["nih_cache"]), str(data["iu_cache"])
        else:
            need = len(nih) * size * size / 1e9 + 2
            if free_gb(a.cache_dir) < need:
                log(f"only {free_gb(a.cache_dir):.0f} GB free for a {need:.0f} GB cache: removing the {a.img_size}px HPO-unused caches")
                for f in Path(a.cache_dir).glob(f"nih_{a.img_size}*"):
                    f.unlink()
            plan["final_cache"] = str(caches(a, data, size, np.arange(len(nih)), "full"))
            plan["final_iu_cache"] = str(iu_cache(a, data, size))
        plan_f.write_text(json.dumps(plan))
        log(f"retrain: {a.encoder} with {plan['best_params']}, seeds {a.seeds}, est {plan['final_epoch_seconds'] / 60:.0f} min/epoch")
        status["final_exit_codes"] = spawn(a, "final", n_workers, n_gpu, argv)
    except Exception as e:
        log(f"retrain failed: {e!r}")
        traceback.print_exc()
        status["final_error"] = repr(e)
    summary = {"status": status, "plan": {k: v for k, v in plan.items() if k not in ("sizes",)}}
    try:
        summary |= analyse(a, data, out, plan)
    except Exception as e:
        log(f"analysis failed: {e!r}")
        traceback.print_exc()
        summary["analysis_error"] = repr(e)
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_hpo.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
