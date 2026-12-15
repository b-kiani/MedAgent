#!/usr/bin/env python
"""Notebook 03: saliency benchmark of all Stage-A encoders + open-data fusion + component ablations.

    python scripts/run_stage_bd.py --src <notebook-01 output>/results [--reanalysis <notebook-02 output>/results]

Reads the finished Stage-A run read-only (--src: runs/<enc>_s<seed>/{best_state.pt,preds.npz}, manifests).
No image encoder is retrained.

X  Saliency benchmark: Grad-CAM pointing game on every NIH test-split expert box and the occlusion
   faithfulness test, for each encoder (one seed, --xai-seed), so encoders are compared on the same boxes
   (exact McNemar vs --reference-encoder, Holm).
F  Open-data fusion: the --fusion-encoder backbone of each seed is frozen and its pooled features are
   extracted once; fusion heads combine them with NIH acquisition/patient metadata (age, sex, view
   position, follow-up number). Configurations: image only, metadata only, 4 fusion blocks x 3 modality-
   dropout rates, and leave-one-variable-out for the best fusion configuration (chosen on validation).
   Every configuration is trained for each seed; the test set is scored with and without metadata.
D  Component ablation table collating: seed ensembling, temperature scaling, QA deferral, metadata fusion.

Metadata note: view position (AP/PA) and follow-up number describe how and how often a patient was
imaged; they carry information about illness severity (e.g. AP films in inpatients). Gains from them are
reported per variable so that such shortcuts are visible rather than hidden in a single number.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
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
from medagent_fm.data.cache import CachedCXR, gpu_prep, open_cache  # noqa: E402
from medagent_fm.eval.analysis import NIH_LABELS, macro_auc, sigmoid, style  # noqa: E402
from medagent_fm.eval.metrics import holm_bonferroni, paired_macro_auc_diff  # noqa: E402
from medagent_fm.models.classifier import ImageClassifier, cam_target_layer  # noqa: E402
from medagent_fm.models.feature_fusion import FeatureFusionClassifier  # noqa: E402
from medagent_fm.xai.benchmark import cluster_boot_mean, load_test_boxes, mcnemar_exact, occlusion_test, pointing_game  # noqa: E402

T0 = time.time()
META_VARS = ["age", "sex", "view", "followup"]


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def load_model(src: Path, enc: str, seed: int, img_size: int, device) -> ImageClassifier:
    model = ImageClassifier(enc, len(NIH_LABELS), pretrained=False, img_size=img_size)
    sd = torch.load(src / "runs" / f"{enc}_s{seed}" / "best_state.pt", map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model.to(device).eval()


# ---------------------------------------------------------------------------------------- stage X
def stage_xai(a, data, device, out: Path) -> dict:
    nih = data["nih"]
    bbox_f = dp.find_file(dp.default_roots(a.data_root), ["BBox_List_2017*.csv"])
    if bbox_f is None:
        log("stage X: BBox_List_2017.csv not found; skipped")
        return {"error": "no bbox file"}
    boxes = load_test_boxes(str(bbox_f), nih, NIH_LABELS)
    mm, geo, _ = open_cache(data["nih_cache"])
    (out / "xai").mkdir(parents=True, exist_ok=True)
    pgs, occs, errors = {}, {}, {}
    for enc in a.encoders:
        run_dir = Path(a.src) / "runs" / f"{enc}_s{a.xai_seed}"
        if not (run_dir / "best_state.pt").exists():
            errors[enc] = "no weights"
            continue
        t = time.time()
        try:
            model = load_model(Path(a.src), enc, a.xai_seed, a.img_size, device)
            layer = cam_target_layer(model)
            pg = pointing_game(model, enc, layer, boxes, mm, geo, a.img_size, NIH_LABELS, device)
            run = np.load(run_dir / "preds.npz")
            occ = occlusion_test(model, enc, layer, mm, run["test_rows"], sigmoid(run["test_logits"].astype(np.float32)),
                                 device, n_images=a.n_occlusion, min_p=a.occlusion_min_p)
            pg.to_csv(out / "xai" / f"pointing_{enc}.csv", index=False)
            occ.to_csv(out / "xai" / f"occlusion_{enc}.csv", index=False)
            pgs[enc], occs[enc] = pg, occ
            log(f"stage X: {enc} hit rate {pg.hit.mean():.3f} on {len(pg)} boxes; occlusion n={len(occ)} ({(time.time() - t) / 60:.1f} min)")
        except Exception as e:  # one encoder failing must not stop the others
            errors[enc] = repr(e)
            log(f"stage X: {enc} FAILED {e!r}")
            traceback.print_exc()
        finally:
            model = None
            torch.cuda.empty_cache() if device.type == "cuda" else None
    if not pgs:
        return {"errors": errors}

    from scipy.stats import wilcoxon

    ref = a.reference_encoder if a.reference_encoder in pgs else next(iter(pgs))
    rows, pvals = [], {}
    for enc, pg in pgs.items():
        lo, hi = cluster_boot_mean(pg.hit.to_numpy(float), pg.image_id.to_numpy(), n_boot=a.n_boot)
        occ = occs[enc]
        r = {"encoder": enc, "seed": a.xai_seed, "n_boxes": len(pg), "hit_rate": pg.hit.mean(), "hit_ci95_low": lo,
             "hit_ci95_high": hi, "chance": pg.chance_hit.mean(), "hit_over_chance": pg.hit.mean() / max(pg.chance_hit.mean(), 1e-9),
             "n_occlusion": len(occ)}
        if len(occ):
            ds, dr = occ.drop_salient.to_numpy(), occ.drop_moved_mask.to_numpy()
            r.update({"occl_mean_drop_salient": ds.mean(), "occl_mean_drop_moved": dr.mean(),
                      "occl_frac_salient_gt_moved": (ds > dr).mean(),
                      "occl_wilcoxon_p": float(wilcoxon(ds, dr).pvalue) if (ds != dr).any() else 1.0})
        if enc != ref:
            m = pg.merge(pgs[ref][["box_id", "hit"]], on="box_id", suffixes=("", "_ref"))
            pvals[enc] = mcnemar_exact(m["hit"].to_numpy(), m["hit_ref"].to_numpy())
            r["mcnemar_p_vs_ref"] = pvals[enc]
        rows.append(r)
    rej = holm_bonferroni(pvals) if pvals else {}
    tab = pd.DataFrame(rows)
    tab["reference"] = ref
    tab["holm_significant_vs_ref"] = tab["encoder"].map(lambda e: rej.get(e) if e in rej else None)
    tab = tab.sort_values("hit_rate", ascending=False)
    tab.to_csv(out / "tables" / "T13_saliency_by_encoder.csv", index=False)
    by_lab = pd.concat([pg.assign(encoder=e) for e, pg in pgs.items()]).groupby(["encoder", "label"]).agg(
        n=("hit", "size"), hit_rate=("hit", "mean"), chance=("chance_hit", "mean")).reset_index()
    by_lab.to_csv(out / "tables" / "T13b_saliency_by_encoder_label.csv", index=False)
    try:
        fig_saliency(tab, out)
    except Exception as e:
        log(f"F8 failed: {e!r}")
    return {"reference": ref, "table": tab.round(4).to_dict("records"), "errors": errors}


def fig_saliency(tab: pd.DataFrame, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    tab = tab.sort_values("hit_rate", ascending=False)
    names = [e.replace("_", "-") for e in tab.encoder]
    x = np.arange(len(tab))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.35})
    ax = axes[0]
    ax.errorbar(x, tab.hit_rate, yerr=[tab.hit_rate - tab.hit_ci95_low, tab.hit_ci95_high - tab.hit_rate],
                fmt="o", color="#4C72B0", ms=4, capsize=2, lw=1)
    ax.scatter(x, tab.chance, marker="_", s=120, color="#8C8C8C", label="chance (box area share)", zorder=3)
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylabel("Pointing-game hit rate")
    ax.set_ylim(0, 1)
    ax.set_title("Grad-CAM maximum inside expert box")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), frameon=False)
    ax = axes[1]
    if "occl_mean_drop_salient" in tab:
        ax.bar(x - 0.18, tab.occl_mean_drop_salient, 0.36, color="#C44E52", label="salient region masked")
        ax.bar(x + 0.18, tab.occl_mean_drop_moved, 0.36, color="#8C8C8C", label="same mask moved")
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylabel("Mean drop in predicted probability")
    ax.set_title("Occlusion faithfulness")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, frameon=False)
    fig.savefig(out / "figures" / "F8_saliency_by_encoder.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------- stage F
@torch.no_grad()
def extract_features(a, data, enc: str, seed: int, device, feat_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    f_feat, f_log = feat_dir / f"{enc}_s{seed}_feats.npy", feat_dir / f"{enc}_s{seed}_logits.npy"
    if f_feat.exists() and f_log.exists():
        return np.load(f_feat, mmap_mode="r"), np.load(f_log)
    model = load_model(Path(a.src), enc, seed, a.img_size, device).to(memory_format=torch.channels_last)
    n = len(data["nih"])
    dl = DataLoader(CachedCXR(data["nih_cache"], np.arange(n), np.zeros((n, 1), np.float32)), batch_size=256,
                    shuffle=False, num_workers=a.workers, pin_memory=device.type == "cuda")
    amp = device.type == "cuda"
    feats, logits = [], []
    for xb, _, _ in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            x = gpu_prep(xb.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
            h = model.enc(x).pooled
            z = model.head(h)
        feats.append(h.half().cpu())
        logits.append(z.float().cpu())
    feats = torch.cat(feats).numpy()
    logits = torch.cat(logits).numpy()
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.save(f_feat, feats)
    np.save(f_log, logits)
    del model
    torch.cuda.empty_cache() if amp else None
    return feats, logits


def check_alignment(src: Path, enc: str, seed: int, logits: np.ndarray) -> dict:
    """The frozen backbone + head must reproduce Stage A's saved test logits (same rows, same model)."""
    run = np.load(src / "runs" / f"{enc}_s{seed}" / "preds.npz")
    saved = run["test_logits"].astype(np.float32)
    mine = logits[run["test_rows"]]
    r = float(np.corrcoef(saved.ravel(), mine.ravel())[0, 1])
    res = {"pearson_r": r, "max_abs_diff": float(np.abs(saved - mine).max())}
    if r < 0.995:
        raise RuntimeError(f"feature extraction does not reproduce Stage A test logits for {enc} s{seed}: {res}")
    return res


def build_metadata(a, nih: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Tabular variables (one column each) and presence masks; standardised with training-split statistics."""
    train = nih["split"].to_numpy() == "train"
    age = np.array(pd.to_numeric(nih["age"], errors="coerce"), dtype=np.float64, copy=True)
    age[(age <= 0) | (age > 100)] = np.nan
    sex = nih["sex"].astype(str).str.upper().map({"M": 1.0, "F": 0.0}).to_numpy(dtype=np.float64)
    view = nih["view"].astype(str).str.upper().map({"AP": 1.0, "PA": 0.0}).to_numpy(dtype=np.float64)
    fu = np.full(len(nih), np.nan)
    de_f = dp.find_file(dp.default_roots(a.data_root), ["Data_Entry_2017*.csv"])
    info = {}
    if de_f is not None:
        de = pd.read_csv(de_f)
        de.columns = [c.strip() for c in de.columns]
        col = next((c for c in de.columns if c.lower().startswith("follow")), None)
        if col:
            m = pd.Series(pd.to_numeric(de[col], errors="coerce").values, index=de["Image Index"].values)
            fu = m.reindex(nih["image_id"].values).to_numpy(dtype=np.float64)
            fu = np.log1p(fu)
    raw = {"age": age, "sex": sex, "view": view, "followup": fu}
    feats, present = {}, {}
    for k, v in raw.items():
        ok = ~np.isnan(v)
        if not ok.any():
            info[k] = "unavailable"
            continue
        mu, sd = np.nanmean(v[train & ok]), np.nanstd(v[train & ok]) + 1e-6
        z = np.where(ok, (v - mu) / sd, 0.0)
        feats[k], present[k] = z.astype(np.float32)[:, None], ok
        info[k] = {"available_frac": float(ok.mean()), "train_mean": float(mu), "train_sd": float(sd)}
    return feats, present, info


def train_head(cfg: dict, X: dict, P: dict, y: torch.Tensor, idx: dict, seed: int, a, device,
               drop_sets: dict | None = None) -> dict:
    """Train a fusion head on frozen features; drop_sets {name: [modalities]} adds test predictions with those
    modalities marked missing (robustness to missing inputs)."""
    mods = cfg["mods"]
    dims = {k: X[k].shape[1] for k in mods}
    torch.manual_seed(seed)
    model = FeatureFusionClassifier(dims, cfg["fusion"], y.shape[1], d=256, droppable=tuple(m for m in mods if m != "image"),
                                    p_drop=cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.head_lr, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    tr = torch.as_tensor(idx["train"])

    def predict(rows: np.ndarray, drop_meta: bool = False, gates: bool = False, drop=()):
        model.eval()
        outs, gsum, gn = [], {}, 0
        with torch.no_grad():
            for k in range(0, len(rows), 4096):
                r = torch.as_tensor(rows[k:k + 4096], device=device)
                f = {m: X[m][r].float() for m in mods}
                p = {m: (torch.zeros_like(P[m][r]) if (m in drop or (drop_meta and m != "image")) else P[m][r]) for m in mods}
                outs.append(model(f, p).float().cpu())
                if gates and getattr(model.fusion, "last_gates", None):
                    for m, w in model.fusion.last_gates.items():
                        gsum[m] = gsum.get(m, 0.0) + float(w.sum())
                    gn += len(r)
        z = torch.cat(outs).numpy()
        return (z, {m: v / gn for m, v in gsum.items()}) if gates else z

    best, best_state, bad, hist = -1.0, None, 0, []
    y_val = y[torch.as_tensor(idx["val"], device=device)].cpu().numpy()
    for ep in range(a.head_epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g)]
        for k in range(0, len(perm), a.head_batch):
            r = perm[k:k + a.head_batch].to(device)
            loss = crit(model({m: X[m][r].float() for m in mods}, {m: P[m][r] for m in mods}), y[r])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        auc = macro_auc(y_val, sigmoid(predict(idx["val"])))
        hist.append(auc)
        if auc > best + 1e-5:
            best, bad, best_state = auc, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= a.head_patience:
                break
    model.load_state_dict(best_state)
    zt, gates = predict(idx["test"], gates=True)
    res = {"val_auc": best, "epochs": len(hist), "test_logits": zt, "gates": gates,
           "test_logits_nometa": predict(idx["test"], drop_meta=True) if any(m != "image" for m in mods) else zt,
           "val_logits": predict(idx["val"]),
           "test_logits_drop": {k: predict(idx["test"], drop=set(v)) for k, v in (drop_sets or {}).items() if set(v) & set(mods)}}
    del model, opt
    return res


def stage_fusion(a, data, device, out: Path) -> dict:
    nih = data["nih"]
    split = nih["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    yall = roe.nih_label_matrix(nih["raw_labels"]).astype(np.float32)
    meta, present, info = build_metadata(a, nih)
    meta_vars = [v for v in META_VARS if v in meta]
    log(f"stage F: metadata variables {meta_vars}; {json.dumps(info)}")
    feat_dir = Path(a.cache_dir) / "features"
    fdir = out / "fusion"
    fdir.mkdir(parents=True, exist_ok=True)
    configs = [{"name": "image_only", "mods": ["image"], "fusion": "concat", "dropout": 0.0, "group": "baseline"},
               {"name": "meta_only", "mods": meta_vars, "fusion": "concat", "dropout": 0.0, "group": "baseline"}]
    for f in a.fusions:
        for p in a.dropouts:
            configs.append({"name": f"{f}_p{p:g}", "mods": ["image"] + meta_vars, "fusion": f, "dropout": float(p), "group": "fusion"})
    y = torch.as_tensor(yall, device=device)
    P = {k: torch.as_tensor(v, device=device) for k, v in present.items()}
    Xm = {k: torch.as_tensor(v, device=device) for k, v in meta.items()}
    runs, align = [], {}

    def run_cfgs(cfgs, seed, X):
        for cfg in cfgs:
            f = fdir / f"{cfg['name']}_s{seed}.npz"
            if f.exists():
                z = np.load(f)
                runs.append({"config": cfg["name"], "seed": seed, "val_auc": float(z["val_auc"]), "epochs": int(z["epochs"]),
                             "gates": json.loads(str(z["gates"]))})
                continue
            t = time.time()
            r = train_head(cfg, X, P | {"image": torch.ones(len(nih), dtype=torch.bool, device=device)}, y, idx, seed, a, device)
            np.savez_compressed(f, test_logits=r["test_logits"].astype(np.float16), test_logits_nometa=r["test_logits_nometa"].astype(np.float16),
                                val_logits=r["val_logits"].astype(np.float16), val_auc=r["val_auc"], epochs=r["epochs"],
                                gates=json.dumps(r["gates"]))
            runs.append({"config": cfg["name"], "seed": seed, "val_auc": r["val_auc"], "epochs": r["epochs"], "gates": r["gates"]})
            log(f"stage F: {cfg['name']} s{seed}: val macro-AUROC {r['val_auc']:.4f}, {r['epochs']} epochs ({time.time() - t:.0f}s)")

    feats_by_seed = {}
    for seed in a.seeds:
        if not (Path(a.src) / "runs" / f"{a.fusion_encoder}_s{seed}" / "best_state.pt").exists():
            log(f"stage F: no weights for {a.fusion_encoder} s{seed}; seed skipped")
            continue
        t = time.time()
        feats, logits = extract_features(a, data, a.fusion_encoder, seed, device, feat_dir)
        align[seed] = check_alignment(Path(a.src), a.fusion_encoder, seed, logits)
        log(f"stage F: features {a.fusion_encoder} s{seed} {feats.shape} ({time.time() - t:.0f}s); alignment {align[seed]}")
        feats_by_seed[seed] = feats
        X = Xm | {"image": torch.as_tensor(np.array(feats), device=device)}
        run_cfgs(configs, seed, X)
        del X
        torch.cuda.empty_cache() if device.type == "cuda" else None
    seeds = list(feats_by_seed)
    rdf = pd.DataFrame(runs)
    fus = rdf[rdf.config.isin([c["name"] for c in configs if c["group"] == "fusion"])]
    best_name = fus.groupby("config").val_auc.mean().idxmax() if len(fus) else None
    if best_name and len(meta_vars) > 1:
        best = next(c for c in configs if c["name"] == best_name)
        loo = [{"name": f"{best_name}_minus_{v}", "mods": ["image"] + [m for m in meta_vars if m != v], "fusion": best["fusion"],
                "dropout": best["dropout"], "group": "leave_one_out", "dropped": v} for v in meta_vars]
        configs += loo
        for seed in seeds:
            X = Xm | {"image": torch.as_tensor(np.array(feats_by_seed[seed]), device=device)}
            run_cfgs(loo, seed, X)
            del X
        rdf = pd.DataFrame(runs)
    rdf.drop(columns=["gates"]).to_csv(out / "tables" / "T12a_fusion_runs.csv", index=False)
    return analyse_fusion(a, nih, idx, yall, configs, seeds, rdf, best_name, align, info, out)


def analyse_fusion(a, nih, idx, yall, configs, seeds, rdf, best_name, align, info, out: Path) -> dict:
    fdir = out / "fusion"
    y = yall[idx["test"]].astype(int)
    pid = nih["patient_id"].to_numpy()[idx["test"]]

    def ens(name, key="test_logits"):
        ps = [sigmoid(np.load(fdir / f"{name}_s{s}.npz")[key].astype(np.float32)) for s in seeds if (fdir / f"{name}_s{s}.npz").exists()]
        return np.mean(ps, 0) if ps else None

    def seed_aucs(name, key="test_logits"):
        return [macro_auc(y, sigmoid(np.load(fdir / f"{name}_s{s}.npz")[key].astype(np.float32))) for s in seeds
                if (fdir / f"{name}_s{s}.npz").exists()]

    base = ens("image_only")
    stage_a = [sigmoid(np.load(Path(a.src) / "runs" / f"{a.fusion_encoder}_s{s}" / "preds.npz")["test_logits"].astype(np.float32)) for s in seeds]
    rows, p_full, p_none = [], {}, {}
    sa = paired_macro_auc_diff(y, base, np.mean(stage_a, 0), pid, n_boot=a.n_boot, seed=1)
    for cfg in configs:
        pe = ens(cfg["name"])
        if pe is None:
            continue
        sa_ = seed_aucs(cfg["name"])
        r = {"config": cfg["name"], "group": cfg["group"], "fusion": cfg["fusion"], "dropout": cfg["dropout"],
             "dropped": cfg.get("dropped", ""), "modalities": "+".join(cfg["mods"]), "n_seeds": len(sa_),
             "seed_mean_test_auc": float(np.mean(sa_)), "seed_sd_test_auc": float(np.std(sa_, ddof=1)) if len(sa_) > 1 else np.nan,
             "val_auc_mean": float(rdf[rdf.config == cfg["name"]].val_auc.mean())}
        d = paired_macro_auc_diff(y, pe, base, pid, n_boot=a.n_boot, seed=2)
        r.update({"ensemble_test_auc": d["auc_a"], "ensemble_ci95_low": d["a_ci95_low"], "ensemble_ci95_high": d["a_ci95_high"],
                  "diff_vs_image_only": d["diff"], "diff_ci95_low": d["diff_ci95_low"], "diff_ci95_high": d["diff_ci95_high"],
                  "p_boot": d["p_boot"]})
        if cfg["name"] != "image_only" and "image" in cfg["mods"]:
            p_full[cfg["name"]] = d["p_boot"]
            pn = ens(cfg["name"], "test_logits_nometa")
            dn = paired_macro_auc_diff(y, pn, base, pid, n_boot=a.n_boot, seed=3)
            r.update({"nometa_ensemble_test_auc": dn["auc_a"], "nometa_diff_vs_image_only": dn["diff"],
                      "nometa_diff_ci95_low": dn["diff_ci95_low"], "nometa_diff_ci95_high": dn["diff_ci95_high"],
                      "nometa_p_boot": dn["p_boot"]})
            p_none[cfg["name"]] = dn["p_boot"]
        g = rdf[rdf.config == cfg["name"]].gates.tolist()
        if g and g[0]:
            for m in g[0]:
                r[f"gate_{m}"] = float(np.mean([x.get(m, np.nan) for x in g]))
        rows.append(r)
    tab = pd.DataFrame(rows)
    hf, hn = holm_bonferroni(p_full) if p_full else {}, holm_bonferroni(p_none) if p_none else {}
    tab["holm_significant"] = tab.config.map(lambda c: hf.get(c) if c in hf else None)
    tab["nometa_holm_significant"] = tab.config.map(lambda c: hn.get(c) if c in hn else None)
    tab.to_csv(out / "tables" / "T12_fusion_summary.csv", index=False)
    per_label = None
    if best_name:
        pb = ens(best_name)
        from sklearn.metrics import roc_auc_score

        ok = [0 < y[:, j].sum() < len(y) for j in range(len(NIH_LABELS))]
        per_label = pd.DataFrame([{"label": l, "n_pos": int(y[:, j].sum()),
                                   "image_only": roc_auc_score(y[:, j], base[:, j]) if ok[j] else np.nan,
                                   best_name: roc_auc_score(y[:, j], pb[:, j]) if ok[j] else np.nan} for j, l in enumerate(NIH_LABELS)])
        per_label["diff"] = per_label[best_name] - per_label["image_only"]
        per_label.to_csv(out / "tables" / "T12b_fusion_best_per_label.csv", index=False)
    try:
        fig_fusion(tab, a, out)
    except Exception as e:
        log(f"F7 failed: {e!r}")
    return {"metadata": info, "alignment": align, "best_config_by_val": best_name,
            "frozen_head_vs_stage_a_end_to_end": {k: round(v, 4) if isinstance(v, float) else v for k, v in sa.items()},
            "table": tab.round(4).to_dict("records")}


def fig_fusion(tab: pd.DataFrame, a, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    fu = tab[tab.group == "fusion"]
    if not len(fu):
        return
    cols = {0.0: "#4C72B0", 0.25: "#DD8452", 0.5: "#55A868"}
    order = [f for f in a.fusions if f in set(fu.fusion)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key, title in [(axes[0], "", "Metadata available at test"), (axes[1], "nometa_", "Metadata missing at test")]:
        for k, p in enumerate(sorted(fu.dropout.unique())):
            s = fu[fu.dropout == p].set_index("fusion").reindex(order)
            x = np.arange(len(order)) + (k - 1) * 0.2
            d, lo, hi = s[f"{key}diff_vs_image_only"], s[f"{key}diff_ci95_low"], s[f"{key}diff_ci95_high"]
            ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o", ms=4, capsize=2, lw=1, color=cols.get(p, "#8C8C8C"),
                        label=f"modality dropout {p:g}")
        ax.axhline(0, color="black", lw=0.6, ls=":")
        ax.set_xticks(range(len(order)), [o.replace("_", "-") for o in order])
        ax.set_title(title)
    axes[0].set_ylabel("Macro-AUROC minus image only")
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.04, -0.14), ncol=3, frameon=False)
    fig.savefig(out / "figures" / "F7_fusion_vs_image_only.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------- stage D
def stage_ablation(a, out: Path, fusion: dict) -> pd.DataFrame:
    """One table of what each pipeline component adds, collated from the tables that measured it."""
    src = Path(a.src)
    rows = []
    t1 = src / "tables" / "T1_encoder_comparison_nih_test.csv"
    if t1.exists():
        t = pd.read_csv(t1).set_index("encoder").loc[a.fusion_encoder]
        rows.append({"component": "seed ensemble (3 seeds) vs single-seed mean", "metric": "macro-AUROC, NIH test",
                     "without": t.seed_mean_macro_auroc, "with": t.ensemble_macro_auroc,
                     "change": t.ensemble_macro_auroc - t.seed_mean_macro_auroc, "source": "T1"})
    t6 = src / "tables" / "T6_calibration_best_encoder.csv"
    if t6.exists():
        t = pd.read_csv(t6)
        rows.append({"component": "temperature scaling", "metric": "macro ECE, NIH test (lower is better)",
                     "without": t.ece_before.mean(), "with": t.ece_after.mean(), "change": t.ece_after.mean() - t.ece_before.mean(),
                     "source": "T6"})
    if a.reanalysis:
        t11 = Path(a.reanalysis) / "tables" / "T11c_deferral_rules.csv"
        if t11.exists():
            t = pd.read_csv(t11)
            t = t[t.rule.str.startswith("margin")].iloc[0]
            rows.append({"component": f"QA deferral ({t.test_deferred_fraction:.0%} of cases deferred)",
                         "metric": "mean per-finding accuracy of accepted cases", "without": t.overall_mean_label_accuracy,
                         "with": t.accepted_mean_label_accuracy, "change": t.gain_mean_label_accuracy,
                         "ci95_low": t.gain_ci95_low, "ci95_high": t.gain_ci95_high, "source": "T11c"})
    if fusion and fusion.get("table"):
        ft = pd.DataFrame(fusion["table"])
        best = fusion.get("best_config_by_val")
        if best in set(ft.config):
            r = ft.set_index("config").loc[best]
            base = r.ensemble_test_auc - r.diff_vs_image_only
            rows.append({"component": f"fusion head {best}, metadata given at test, vs frozen image head",
                         "metric": "macro-AUROC, NIH test", "without": base, "with": r.ensemble_test_auc,
                         "change": r.diff_vs_image_only, "ci95_low": r.diff_ci95_low, "ci95_high": r.diff_ci95_high, "source": "T12"})
            # Same head with every metadata input masked at test time: if this keeps the gain, the gain comes from
            # the head architecture, not from the metadata.
            if pd.notna(r.get("nometa_ensemble_test_auc", np.nan)):
                rows.append({"component": f"fusion head {best}, metadata masked at test, vs frozen image head",
                             "metric": "macro-AUROC, NIH test", "without": base, "with": r.nometa_ensemble_test_auc,
                             "change": r.nometa_diff_vs_image_only, "ci95_low": r.nometa_diff_ci95_low,
                             "ci95_high": r.nometa_diff_ci95_high, "source": "T12"})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "tables" / "T15_component_ablation.csv", index=False)
    return tab


# ---------------------------------------------------------------------------------------- main
def main(argv=None):
    global T0
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="results folder of the finished Stage-A run (read-only)")
    ap.add_argument("--reanalysis", default=None, help="results folder of the re-analysis (for T11c), optional")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--cache-dir", default="/tmp/medagent_cache")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--encoders", nargs="+", default=["densenet121", "resnet50", "convnext_tiny", "vit_base", "swin_tiny", "dinov2_vitb14"])
    ap.add_argument("--xai-seed", type=int, default=13)
    ap.add_argument("--reference-encoder", default="convnext_tiny")
    ap.add_argument("--n-occlusion", type=int, default=600)
    ap.add_argument("--occlusion-min-p", type=float, default=0.5)
    ap.add_argument("--fusion-encoder", default="convnext_tiny")
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--fusions", nargs="+", default=["concat", "gated", "cross_attn", "hierarchical"])
    ap.add_argument("--dropouts", nargs="+", type=float, default=[0.0, 0.25, 0.5])
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--head-patience", type=int, default=4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--head-batch", type=int, default=1024)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only; must match the source run")
    ap.add_argument("--skip-xai", action="store_true")
    ap.add_argument("--skip-fusion", action="store_true")
    a = ap.parse_args(argv)
    out, src = Path(a.out), Path(a.src)
    for d in ("tables", "figures", "manifests"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for f in (src / "manifests").glob("*_manifest.*"):
        if not (out / "manifests" / f.name).exists():
            shutil.copy2(f, out / "manifests" / f.name)
        relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", device, "gpus", torch.cuda.device_count(), "| source", src)
    data = roe.prepare_data(a)
    summary = {"source": str(src), "args": vars(a)}
    if not a.skip_xai:
        log("stage X: saliency benchmark")
        try:
            summary["saliency"] = stage_xai(a, data, device, out)
        except Exception as e:
            log(f"stage X failed: {e!r}")
            traceback.print_exc()
            summary["saliency_error"] = repr(e)
    fusion = {}
    if not a.skip_fusion:
        log("stage F: open-data fusion")
        try:
            fusion = stage_fusion(a, data, device, out)
            summary["fusion"] = fusion
        except Exception as e:
            log(f"stage F failed: {e!r}")
            traceback.print_exc()
            summary["fusion_error"] = repr(e)
    try:
        summary["component_ablation"] = stage_ablation(a, out, fusion).round(4).to_dict("records")
    except Exception as e:
        log(f"stage D failed: {e!r}")
        summary["ablation_error"] = repr(e)
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_stage_bd.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
