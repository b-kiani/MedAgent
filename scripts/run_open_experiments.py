"""MedAgent-FM open-data experiment suite (runs unattended in one Kaggle GPU session).

Stage 0  unified manifests for NIH ChestX-ray14 and IU X-ray (data_pipeline)
Stage 1  uint8 image cache (memmap) at --img-size for fast GPU training
Stage 2  Stage-A encoder comparison: encoders x seeds, NIH official split, early stopping on val
         macro-AUROC, logits saved for val / NIH test / IU frontal (external)
Stage 3  analysis: encoder comparison with patient-level bootstrap CIs, DeLong + Holm, external IU
         validation, temperature scaling, subgroup fairness, selective prediction (QA-agent deferral)
Stage 4  explainability + agents: Grad-CAM pointing game on NIH expert boxes, occlusion faithfulness
         test, 8-agent orchestrator traces with QA abstention on test cases

Experiments that need credentialed data (EHR fusion, prognosis, report generation on MIMIC) are not
run here; see configs/experiments_phase1.yaml stage_b.

Every stage writes to --out; a time budget skips remaining training runs so the session never hits
Kaggle's 12 h limit before analysis has run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.cache import CachedCXR, box_to_input_frame, build_cache, gpu_prep, open_cache  # noqa: E402
from medagent_fm.eval.analysis import IU_FROM_NIH, NIH_LABELS, analyze, macro_auc, nih_label_matrix, sigmoid, write_dashboard  # noqa: E402
from medagent_fm.models.classifier import ENCODER_LR, ImageClassifier, cam_target_layer  # noqa: E402
from medagent_fm.utils.repro import describe_hardware, seed_everything  # noqa: E402

T0 = time.time()
WORKER = ""  # "[gpu k] " inside a per-GPU training worker

# Default seconds per epoch on one T4, used only until a real epoch of that encoder has been timed.
# Deliberately pessimistic (Kaggle T4x2 DataParallel measured 1088 s/epoch for densenet121).
EPOCH_S_DEFAULT = {"densenet121": 1300.0, "resnet50": 1000.0, "convnext_tiny": 1200.0,
                   "vit_base": 1800.0, "swin_tiny": 1500.0, "dinov2_vitb14": 2200.0}
# Per-process batch caps (16 GB T4, fp16); an OOM halves the batch once and retries.
BATCH_CAP = {"vit_base": 64, "dinov2_vitb14": 64}
INFER_S = 420.0  # val + NIH test + IU inference after training, with margin


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {WORKER}", *a, flush=True)


class SkipRun(Exception):
    pass


def read_table(p: str | Path) -> pd.DataFrame:
    p = str(p)
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)


# ------------------------------------------------------------------------------------ stage 0/1
def prepare_data(a) -> dict:
    man_dir = Path(a.out) / "manifests"
    res = {}
    for ds in ("nih", "iu"):
        hit = list(man_dir.glob(f"{ds}_manifest.*"))
        if not hit:
            log(f"stage 0: building {ds} manifest")
            dp.run(ds, a.data_root, str(man_dir), skip_qa=True)
            hit = list(man_dir.glob(f"{ds}_manifest.*"))
        res[ds] = read_table(hit[0])
    nih = res["nih"][res["nih"]["image_path"].notna()].reset_index(drop=True)
    iu = res["iu"][(res["iu"]["view"] == "FRONTAL") & res["iu"]["image_path"].notna()].reset_index(drop=True)
    if a.max_images:
        keep = nih.groupby("split", sort=False).head(a.max_images // 3)
        nih = keep.reset_index(drop=True)
        iu = iu.head(a.max_images // 3).reset_index(drop=True)
    cache = Path(a.cache_dir)
    for name, df in (("nih", nih), ("iu", iu)):
        pref = cache / f"{name}_{a.img_size}"
        meta_f = Path(str(pref) + "_meta.json")
        if meta_f.exists() and json.loads(meta_f.read_text())["n"] == len(df):
            continue
        log(f"stage 1: caching {len(df)} {name} images at {a.img_size}px")
        m = build_cache(df["image_path"].tolist(), pref, size=a.img_size, workers=a.cache_workers)
        log(f"stage 1: {name} cache done, failed={m['failed']}")
    return {"nih": nih, "iu": iu, "nih_cache": cache / f"nih_{a.img_size}", "iu_cache": cache / f"iu_{a.img_size}"}


# ------------------------------------------------------------------------------------ stage 2
@torch.no_grad()
def predict_logits(model, loader, device, amp):
    model.eval()
    out = []
    for xb, _, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            xin = gpu_prep(xb.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
            out.append(model(xin).float().cpu())
    return torch.cat(out).numpy()


def epoch_estimate(out: Path, enc: str) -> float:
    """Mean measured seconds/epoch for this encoder across finished or running jobs, else the default."""
    secs = []
    for h in (out / "runs").glob(f"{enc}_s*/history.csv"):
        try:
            secs += pd.read_csv(h)["epoch_seconds"].tolist()
        except Exception:
            pass
    return float(np.mean(secs)) if secs else EPOCH_S_DEFAULT.get(enc, 1800.0)


def train_one(a, data, enc: str, seed: int, device, deadline: float, bs_override: int | None = None) -> dict:
    run_dir = Path(a.out) / "runs" / f"{enc}_s{seed}"
    if (run_dir / "preds.npz").exists():
        log(f"skip {enc} s{seed}: already done")
        return json.loads((run_dir / "metrics.json").read_text())
    est = epoch_estimate(Path(a.out), enc)
    if time.time() + a.min_epochs * est + INFER_S > deadline:
        raise SkipRun(f"needs ~{(a.min_epochs * est + INFER_S) / 60:.0f} min, {(deadline - time.time()) / 60:.0f} min left")
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed, deterministic=False)  # cudnn autotune for speed; seeds still fix data order/init
    torch.backends.cudnn.benchmark = True
    nih = data["nih"]
    y = nih_label_matrix(nih["raw_labels"])
    idx = {s: np.where(nih["split"].to_numpy() == s)[0] for s in ("train", "val", "test")}
    if a.max_train and len(idx["train"]) > a.max_train:
        idx["train"] = np.random.default_rng(seed).choice(idx["train"], a.max_train, replace=False)
    amp = device.type == "cuda"
    ngpu = torch.cuda.device_count() if amp else 0
    if a.parallel_gpus and ngpu > 1:
        ngpu = 1  # never DataParallel when GPUs are split between worker processes
    bs = bs_override or min(a.batch_size, BATCH_CAP.get(enc, a.batch_size)) * max(1, ngpu)
    mk = lambda rows, sh, pref, labels: DataLoader(CachedCXR(pref, rows, labels), batch_size=bs, shuffle=sh,
                                                   num_workers=a.workers, pin_memory=amp, drop_last=sh,
                                                   persistent_workers=sh and a.workers > 0)
    tr = mk(idx["train"], True, data["nih_cache"], y[idx["train"]])
    va = mk(idx["val"], False, data["nih_cache"], y[idx["val"]])
    te = mk(idx["test"], False, data["nih_cache"], y[idx["test"]])
    iu = data["iu"]
    iu_names = dp.FINDINGS
    y_iu = iu[[f"y_{f}" for f in iu_names]].to_numpy()
    iul = mk(np.arange(len(iu)), False, data["iu_cache"], np.zeros((len(iu), len(NIH_LABELS)), np.float32))

    model = ImageClassifier(enc, len(NIH_LABELS), pretrained=not a.no_pretrained, img_size=a.img_size)
    model = model.to(memory_format=torch.channels_last)
    if ngpu > 1:
        model = nn.DataParallel(model)
    model.to(device)
    log(f"start {enc} s{seed}: batch {bs}, est {est / 60:.0f} min/epoch, {(deadline - time.time()) / 3600:.2f} h to deadline")
    lr = a.lr or ENCODER_LR.get(enc, 1e-4)
    wd = 0.05 if enc in ("vit_base", "swin_tiny", "dinov2_vitb14") else 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = a.epochs * max(1, len(tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)
    crit = nn.BCEWithLogitsLoss()
    best, bad, hist, t_start = -1.0, 0, [], time.time()
    core = lambda: model.module if hasattr(model, "module") else model
    best_path = run_dir / "best_state.pt"
    stop_reason = None
    for ep in range(a.epochs):
        model.train()
        t0, losses = time.time(), []
        for xb, yb, _ in tr:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                xin = gpu_prep(xb, augment=True).contiguous(memory_format=torch.channels_last)
                loss = crit(model(xin).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        zv = predict_logits(model, va, device, amp)
        auc = macro_auc(y[idx["val"]], sigmoid(zv))
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_macro_auroc": auc,
                     "epoch_seconds": time.time() - t0})
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)  # per epoch: feeds epoch_estimate
        log(f"{enc} s{seed} ep{ep}: loss {np.mean(losses):.4f} val macro-AUROC {auc:.4f} ({time.time() - t0:.0f}s)")
        stop_reason = None
        if auc > best:
            best, bad = auc, 0
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in core().state_dict().items()}, best_path)
        else:
            bad += 1
            if bad >= a.patience:
                stop_reason = "early stopping"
        ep_s = time.time() - t0
        if stop_reason is None and ep < a.epochs - 1 and time.time() + 1.1 * ep_s + INFER_S > deadline:
            stop_reason = "deadline"
            log(f"{enc} s{seed}: stopping after ep{ep} to stay inside the time budget")
        if stop_reason:
            break
    train_seconds = time.time() - t_start
    sd = torch.load(best_path, map_location=device)
    core().load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    zv, zt, zi = (predict_logits(model, l, device, amp) for l in (va, te, iul))
    test_auc = macro_auc(y[idx["test"]], sigmoid(zt))
    np.savez_compressed(run_dir / "preds.npz", val_logits=zv.astype(np.float16), test_logits=zt.astype(np.float16),
                        iu_logits=zi.astype(np.float16), val_y=y[idx["val"]], test_y=y[idx["test"]],
                        iu_y=y_iu.astype(np.int8), iu_label_names=np.array(iu_names),
                        test_rows=idx["test"], val_rows=idx["val"], labels=np.array(NIH_LABELS))
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    m = {"encoder": enc, "seed": seed, "lr": lr, "weight_decay": wd, "batch_size": bs, "img_size": a.img_size,
         "epochs_max": a.epochs, "epochs_run": len(hist), "patience": a.patience, "best_val_macro_auroc": best,
         "test_macro_auroc": test_auc, "train_seconds": train_seconds, "n_gpus": ngpu,
         "n_train": int(len(idx["train"])), "n_val": int(len(idx["val"])), "n_test": int(len(idx["test"])),
         "n_iu_external": int(len(iu)), "pretrained": not a.no_pretrained,
         "stopped_by": stop_reason or "max_epochs", "gpu": WORKER.strip() or "all"}
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    log(f"done {enc} s{seed}: test macro-AUROC {test_auc:.4f}, {train_seconds / 60:.1f} min")
    del model, opt
    torch.cuda.empty_cache() if amp else None
    return m


# ------------------------------------------------------------------------------------ stage 4
def explainability_and_agents(a, data, best_enc: str, device, summary: dict) -> dict:
    from medagent_fm.agents import Case, build_default_team
    from medagent_fm.xai.explain import GradCAM, occlusion_counterfactual

    out = Path(a.out)
    seeds = sorted(int(d.name.rsplit("_s", 1)[1]) for d in (out / "runs").glob(f"{best_enc}_s*") if (d / "best_state.pt").exists())
    seed = seeds[0]
    model = ImageClassifier(best_enc, len(NIH_LABELS), pretrained=False, img_size=a.img_size)
    sd = torch.load(out / "runs" / f"{best_enc}_s{seed}" / "best_state.pt", map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    model.to(device).eval()
    layer = cam_target_layer(model)
    layout = "tokens" if best_enc in ("vit_base", "dinov2_vitb14") else ("nhwc" if best_enc == "swin_tiny" else "nchw")
    n_prefix = getattr(model.enc.model, "num_prefix_tokens", 1)
    cam = GradCAM(model, layer, layout=layout, n_prefix=n_prefix)
    mm, geo, _ = open_cache(data["nih_cache"])
    nih = data["nih"]
    res: dict = {"encoder": best_enc, "seed": seed}

    # pointing game on NIH expert boxes (test split only)
    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    rows = []
    if bbox_f is not None:
        bb = pd.read_csv(bbox_f)
        bb.columns = [c.strip() for c in bb.columns]
        xcol, ycol, wcol, hcol = [c for c in bb.columns if c.lower().startswith(("bbox", "y", "w", "h"))][:4]
        pos = pd.Series(np.arange(len(nih)), index=nih["image_id"].values)
        test_ids = set(nih.loc[nih["split"] == "test", "image_id"])
        bb = bb[bb["Image Index"].isin(test_ids)]
        lab_map = {"Infiltrate": "Infiltration"}
        for _, r in bb.iterrows():
            lab = lab_map.get(r["Finding Label"], r["Finding Label"])
            if lab not in NIH_LABELS:
                continue
            i = int(pos[r["Image Index"]])
            x0, y0, w, h = box_to_input_frame(r[xcol], r[ycol], r[wcol], r[hcol], geo[i])
            x = gpu_prep(torch.from_numpy(np.array(mm[i]))[None, None].to(device))
            c = cam(x, NIH_LABELS.index(lab))[0]
            py, px = np.unravel_index(np.argmax(c), c.shape)
            hit = (x0 <= px <= x0 + w) and (y0 <= py <= y0 + h)
            _, _, scale, padx, pady = geo[i]
            content = (a.img_size - 2 * padx) * (a.img_size - 2 * pady)
            rows.append({"image_id": r["Image Index"], "label": lab, "hit": bool(hit),
                         "chance_hit": float(min(1.0, w * h / max(content, 1)))})
        pg = pd.DataFrame(rows)
        if len(pg):
            pg.to_csv(out / "tables" / "T9_pointing_game.csv", index=False)
            agg = pg.groupby("label").agg(n=("hit", "size"), hit_rate=("hit", "mean"), chance=("chance_hit", "mean"))
            agg.to_csv(out / "tables" / "T9b_pointing_game_by_label.csv")
            res["pointing_game"] = {"n_boxes": int(len(pg)), "hit_rate": float(pg.hit.mean()), "chance": float(pg.chance_hit.mean())}

    # occlusion faithfulness on test images with a confident positive prediction
    run = np.load(out / "runs" / f"{best_enc}_s{seed}" / "preds.npz")
    p_test = sigmoid(run["test_logits"])
    test_rows = run["test_rows"]
    top = p_test.argmax(1)
    cand = np.where(p_test.max(1) > a.occlusion_min_p)[0]
    cand = np.random.default_rng(0).choice(cand, min(len(cand), a.n_occlusion), replace=False) if len(cand) else cand
    drops_s, drops_r = [], []
    for k in range(0, len(cand), 16):
        chunk = cand[k:k + 16]
        for j in np.unique(top[chunk]):
            sub = chunk[top[chunk] == j]
            x = gpu_prep(torch.from_numpy(np.stack([np.array(mm[test_rows[t]]) for t in sub]))[:, None].to(device))
            c = cam(x, int(j))
            o = occlusion_counterfactual(lambda z: model(z), x, c, int(j), seed=int(k))
            drops_s += o["drop_salient"].tolist()
            drops_r += o["drop_random"].tolist()
    if drops_s:
        from scipy.stats import wilcoxon

        ds, dr = np.array(drops_s), np.array(drops_r)
        res["occlusion"] = {"n_images": int(len(ds)), "mean_drop_salient": float(ds.mean()), "mean_drop_moved_mask": float(dr.mean()),
                            "frac_salient_gt_moved": float((ds > dr).mean()), "wilcoxon_p": float(wilcoxon(ds, dr).pvalue)}
        pd.DataFrame({"drop_salient": ds, "drop_moved_mask": dr}).to_csv(out / "tables" / "T10_occlusion.csv", index=False)

    # agent orchestrator traces with QA abstention on test cases (perception = seed-ensemble probabilities),
    # threshold-relative logit re-centring (see medagent_fm.agents.evaluate)
    from medagent_fm.agents.evaluate import qa_evaluate
    thr = summary.get("thresholds_youden_val", {})
    runs_best = [np.load(d / "preds.npz") for d in sorted((out / "runs").glob(f"{best_enc}_s*"))]
    p_ens = np.mean([sigmoid(r["test_logits"]) for r in runs_best], 0)
    y_test = runs_best[0]["test_y"]
    p_val = np.mean([sigmoid(r["val_logits"].astype(np.float32)) for r in runs_best], 0)
    case_ids = [str(nih.loc[r, "image_id"]) for r in runs_best[0]["test_rows"]]
    qa = qa_evaluate(p_ens, y_test, np.array([thr.get(l, 0.5) for l in NIH_LABELS]), list(NIH_LABELS), case_ids,
                     p_val=p_val, target_deferral=0.2, n_cases=a.n_agent_cases)
    qa["decisions"].to_csv(out / "tables" / "T11_agent_qa_decisions.csv", index=False)
    qa["sweep"].to_csv(out / "tables" / "T11b_agent_qa_delta_sweep.csv", index=False)
    (out / "agent_traces_example.json").write_text(json.dumps(qa["traces"], indent=1, default=str))
    res["agents"] = qa["summary"]
    cam.remove()

    # F6: Grad-CAM examples with expert boxes
    if rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        from medagent_fm.eval.analysis import style

        style()
        pg = pd.DataFrame(rows)
        ex = pg.groupby("label").head(1).head(6)
        cam2 = GradCAM(model, layer, layout=layout, n_prefix=n_prefix)
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
        bbx = pd.read_csv(bbox_f)
        bbx.columns = [c.strip() for c in bbx.columns]
        xcol, ycol, wcol, hcol = [c for c in bbx.columns if c.lower().startswith(("bbox", "y", "w", "h"))][:4]
        pos = pd.Series(np.arange(len(nih)), index=nih["image_id"].values)
        for ax, (_, r) in zip(axes.ravel(), ex.iterrows()):
            i = int(pos[r["image_id"]])
            br = bbx[(bbx["Image Index"] == r["image_id"])].iloc[0]
            x0, y0, w, h = box_to_input_frame(br[xcol], br[ycol], br[wcol], br[hcol], geo[i])
            x = gpu_prep(torch.from_numpy(np.array(mm[i]))[None, None].to(device))
            c = cam2(x, NIH_LABELS.index(r["label"]))[0]
            ax.imshow(np.array(mm[i]), cmap="gray")
            ax.imshow(c, cmap="inferno", alpha=0.35)
            ax.add_patch(Rectangle((x0, y0), w, h, fill=False, ec="#4CC9F0", lw=1.2))
            ax.set_title(f"{r['label']} ({'hit' if r['hit'] else 'miss'})", fontsize=8)
            ax.axis("off")
        for ax in axes.ravel()[len(ex):]:
            ax.axis("off")
        fig.suptitle(f"Grad-CAM ({best_enc}) against radiologist boxes (blue), NIH test split", fontsize=9, x=0.01, ha="left")
        fig.savefig(out / "figures" / "F6_gradcam_examples.png")
        plt.close(fig)
        cam2.remove()
    return res


def claim(out: Path, job: str) -> bool:
    """Atomically claim a job so that parallel workers never train the same run."""
    d = out / "claims"
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(d / f"{job}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def run_jobs(a, data, device, deadline: float) -> dict:
    """Seed-major queue: every encoder gets seed 42 before any encoder gets a second seed."""
    out = Path(a.out)
    status = {"completed": [], "skipped_time_budget": [], "failed": []}
    for seed in a.seeds:
        for enc in a.encoders:
            job = f"{enc}_s{seed}"
            if not claim(out, job):
                continue
            bs = None
            for attempt in range(2):
                try:
                    train_one(a, data, enc, seed, device, deadline, bs_override=bs)
                    status["completed"].append(job)
                    break
                except SkipRun as e:
                    log(f"time budget: skipping {job} ({e})")
                    status["skipped_time_budget"].append(job)
                    break
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    cap = min(a.batch_size, BATCH_CAP.get(enc, a.batch_size))
                    bs = max(8, (bs or cap) // 2)
                    if attempt == 0:
                        log(f"OOM on {job}; retrying with batch {bs}")
                        continue
                    log(f"FAILED {job}: {e!r}")
                    status["failed"].append({"run": job, "error": repr(e)})
                except Exception as e:
                    log(f"FAILED {job}: {e!r}")
                    traceback.print_exc()
                    status["failed"].append({"run": job, "error": repr(e)})
                    break
            tag = f"_w{a.worker_id}" if a.worker_id is not None else ""
            (out / f"run_status{tag}.json").write_text(json.dumps(status, indent=2))
    return status


def main(argv=None):
    global T0, WORKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--encoders", nargs="+", default=["densenet121", "resnet50", "convnext_tiny", "vit_base", "swin_tiny", "dinov2_vitb14"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 13, 2026])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--min-epochs", type=int, default=2, help="skip a run that cannot fit this many epochs")
    ap.add_argument("--batch-size", type=int, default=96, help="per GPU (capped per encoder, see BATCH_CAP)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers per training process")
    ap.add_argument("--no-parallel-gpus", dest="parallel_gpus", action="store_false",
                    help="use DataParallel in one process instead of one training process per GPU")
    ap.add_argument("--force-workers", type=int, default=None, help=argparse.SUPPRESS)  # CPU tests of the worker path
    ap.add_argument("--worker-id", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="tiny smoke test")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--time-budget-h", type=float, default=9.5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-occlusion", type=int, default=600)
    ap.add_argument("--occlusion-min-p", type=float, default=0.5)
    ap.add_argument("--n-agent-cases", type=int, default=500)
    a = ap.parse_args(argv)
    if a.t0 is not None:
        T0 = a.t0
    if a.worker_id is not None:
        WORKER = f"[gpu {a.worker_id}]"
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if a.worker_id is None:
        (out / "environment.json").write_text(json.dumps(describe_hardware() | {"args": vars(a)}, indent=2, default=str))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", device, "gpus", torch.cuda.device_count())

    data = prepare_data(a)
    deadline = T0 + a.time_budget_h * 3600
    n_gpu = torch.cuda.device_count()
    n_workers = a.force_workers or (n_gpu if (a.parallel_gpus and n_gpu > 1) else 1)
    if a.worker_id is not None:  # child: train its share of the queue, then exit
        st = run_jobs(a, data, device, deadline)
        (out / f"run_status_w{a.worker_id}.json").write_text(json.dumps(st, indent=2))
        return
    if n_workers > 1:
        log(f"stage 2: {n_workers} training workers, one per GPU, sharing a seed-major job queue")
        base = list(argv) if argv is not None else sys.argv[1:]
        procs = []
        for k in range(n_workers):
            env = dict(os.environ)
            if n_gpu > 1:
                env["CUDA_VISIBLE_DEVICES"] = str(k)
            cmd = [sys.executable, str(Path(__file__).resolve()), *base, "--worker-id", str(k), "--t0", repr(T0)]
            procs.append(subprocess.Popen(cmd, env=env))
        codes = [p.wait() for p in procs]
        log(f"stage 2: workers exited with codes {codes}")
        status = {"completed": [], "skipped_time_budget": [], "failed": [], "worker_exit_codes": codes}
        for k in range(n_workers):
            f = out / f"run_status_w{k}.json"
            if f.exists():
                st = json.loads(f.read_text())
                for key in ("completed", "skipped_time_budget", "failed"):
                    status[key] += st.get(key, [])
    else:
        status = run_jobs(a, data, device, deadline)
    (out / "run_status.json").write_text(json.dumps(status, indent=2))

    nih = data["nih"]
    test_meta = nih[nih["split"] == "test"].reset_index(drop=True)
    summary = {}
    try:
        log("stage 3: analysis")
        summary = analyze(out, test_meta, n_boot=a.n_boot)
    except Exception as e:
        log(f"analysis failed: {e!r}")
        traceback.print_exc()
        summary = {"analysis_error": repr(e)}
    try:
        write_dashboard(out, out / "experiments_dashboard.md")
    except Exception as e:
        log(f"dashboard failed: {e!r}")
    if "best_encoder" in summary:
        try:
            log("stage 4: explainability and agents")
            summary["explainability_and_agents"] = explainability_and_agents(a, data, summary["best_encoder"], device, summary)
        except Exception as e:
            log(f"stage 4 failed: {e!r}")
            traceback.print_exc()
            summary["stage4_error"] = repr(e)
    summary["run_status"] = status
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log("all stages finished")


if __name__ == "__main__":
    main()
