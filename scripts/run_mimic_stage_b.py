#!/usr/bin/env python
"""Stage B on MIMIC (LOCAL / INSTITUTIONAL GPU ONLY): image + report indication + EHR fusion.

    python scripts/run_mimic_stage_b.py \\
        --mimic-cxr-jpg /data/physionet/mimic-cxr-jpg/2.1.0 \\
        --reports /data/physionet/mimic-cxr/2.1.0/mimic-cxr-reports.zip \\
        --mimic-iv /data/physionet/mimiciv/3.1 \\
        --work /data/medagent_work --out ./results_mimic

Never run this on Kaggle, Colab or any shared/online platform: the PhysioNet data use agreement forbids it,
and the script refuses to start there. Outputs (tables, figures, model weights) contain no images or text,
but check your DUA before sharing derived artefacts; aggregate tables and figures are normally fine.

Pipeline (each step is cached under --work and resumes after an interruption):
 1 cohort      MIMIC-CXR-JPG frontal images (PA/AP), official split, 14 CheXpert labels (uncertain -> 0)
 2 cache       uint8 image cache at --img-size
 3 backbone    convnext-tiny trained on the training split, one per --seeds (same recipe as Stage A, or the
               tuned setting from notebook 04 via --hp-json); pooled features + logits for every image
 4 text        frozen CXR-BERT embedding of the report's INDICATION/HISTORY only (order-time text; the
               labels come from FINDINGS/IMPRESSION, which are never used)
 5 EHR         age and sex at the study; 8 blood labs measured in the --lab-window-h hours BEFORE the image
 6 fusion      heads on frozen features: image only, text only, EHR only, image+text, image+EHR, and all
               modalities x {concat, gated, cross_attn, hierarchical} x modality dropout {0, .25, .5};
               leave-one-modality-out for the best configuration (chosen on validation)
 7 analysis    official test split, patient-level paired bootstrap vs image only, Holm; robustness with
               text / labs / all non-image inputs missing at test; gate weights
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.cache import CachedCXR, build_cache, gpu_prep  # noqa: E402
from medagent_fm.data.mimic_multimodal import CHEXPERT_14, ehr_before_study, frontal_cohort, load_indications  # noqa: E402
from medagent_fm.eval.analysis import macro_auc, sigmoid, style  # noqa: E402
from medagent_fm.eval.metrics import holm_bonferroni, paired_macro_auc_diff  # noqa: E402

T0 = time.time()
LAB_FEATS = sorted(set(dp.LAB_LABELS.values()))


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


# ------------------------------------------------------------------------------------ steps 1-2
def step_cohort(a, work: Path) -> pd.DataFrame:
    f = work / "mimic_frontal_cohort.pkl"
    if f.exists():
        return pd.read_pickle(f)
    log("step 1: cohort")
    m = frontal_cohort(a.mimic_cxr_jpg, check_files=a.check_files)
    if a.max_images:
        m = m.groupby("split", group_keys=False).apply(lambda d: d.head(a.max_images // 3)).reset_index(drop=True)
    m.to_pickle(f)
    log(f"cohort: {len(m)} frontal images, {m.patient_id.nunique()} patients, splits {m.split.value_counts().to_dict()}")
    return m


def step_cache(a, work: Path, m: pd.DataFrame) -> Path:
    pref = work / "cache" / f"mimic_{a.img_size}"
    meta = Path(str(pref) + "_meta.json")
    if not (meta.exists() and json.loads(meta.read_text())["n"] == len(m)):
        log(f"step 2: caching {len(m)} images at {a.img_size}px")
        r = build_cache(m["image_path"].tolist(), pref, size=a.img_size, workers=a.cache_workers)
        log(f"cache done, failed={r['failed']}")
    return pref


# ------------------------------------------------------------------------------------ step 3
@torch.no_grad()
def features(model, cache: Path, n: int, device, workers: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    dl = DataLoader(CachedCXR(cache, np.arange(n), np.zeros((n, 1), np.float32)), batch_size=256, num_workers=workers)
    amp = device.type == "cuda"
    fs, zs = [], []
    for xb, _, _ in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            x = gpu_prep(xb.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
            h = model.enc(x).pooled
            zs.append(model.head(h).float().cpu())
        fs.append(h.half().cpu())
    return torch.cat(fs).numpy(), torch.cat(zs).numpy()


def step_backbones(a, work: Path, m: pd.DataFrame, y: np.ndarray, idx: dict, cache: Path, device) -> dict:
    import run_hpo

    hp = {"lr": a.lr, "weight_decay": a.weight_decay, "batch_size": a.batch_size, "img_size": a.img_size, "loss": a.loss}
    if a.hp_json:
        tuned = json.loads(Path(a.hp_json).read_text())
        tuned = tuned.get("best_trial", {}).get("params", tuned)
        hp.update({k: tuned[k] for k in hp if k in tuned and k != "img_size"})
        log(f"using tuned setting {hp} (image size kept at {a.img_size})")
    run_hpo.WORKER = ""
    out = {}
    for seed in a.seeds:
        d = work / "backbones" / f"convnext_tiny_s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        ff, fz = d / "feats.npy", d / "logits.npy"
        if not (ff.exists() and fz.exists()):
            log(f"step 3: training convnext-tiny seed {seed} on {len(idx['train'])} images, {hp}")
            r = run_hpo.fit(a, "convnext_tiny", hp, cache, idx["train"], y[idx["train"]], idx["val"], y[idx["val"]],
                            a.epochs, device, seed=seed, patience=a.patience, save_to=d / "best_state.pt")
            model = r.pop("model")
            sd = torch.load(d / "best_state.pt", map_location=device)
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            pd.DataFrame(r["history"]).to_csv(d / "history.csv", index=False)
            f, z = features(model, cache, len(m), device, a.workers)
            np.save(ff, f)
            np.save(fz, z)
            (d / "metrics.json").write_text(json.dumps({"seed": seed, **hp, "best_val_auc": r["best_val_auc"],
                                                        "test_auc": macro_auc(y[idx["test"]], sigmoid(z[idx["test"]])),
                                                        "epochs_run": len(r["history"])}, indent=2))
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None
        out[seed] = {"feats": ff, "logits": fz, "metrics": json.loads((d / "metrics.json").read_text())}
        log(f"backbone s{seed}: {out[seed]['metrics']}")
    return out


# ------------------------------------------------------------------------------------ steps 4-5
def step_text(a, work: Path, m: pd.DataFrame, device) -> tuple[np.ndarray, np.ndarray]:
    ff = work / f"text_{a.text_model}.npy"
    fi = work / "indications.pkl"
    if not fi.exists():
        log("step 4: extracting INDICATION/HISTORY sections from the reports")
        pd.DataFrame({"study_num": m["study_num"], "indication": load_indications(a.reports, m)}).to_pickle(fi)
    ind = pd.read_pickle(fi)["indication"].fillna("").to_numpy()
    present = np.array([len(t) > 0 for t in ind])
    if not ff.exists() and a.text_model == "hashing":
        from sklearn.feature_extraction.text import HashingVectorizer

        log("step 4: hashing bag-of-words embedding of the indications (no download; lightweight baseline)")
        hv = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2", ngram_range=(1, 2))
        np.save(ff, hv.transform(list(ind)).toarray().astype(np.float16))
    if not ff.exists():
        from medagent_fm.models.encoders import TextEncoder

        used = a.text_model
        try:
            enc = TextEncoder(used, freeze=True).to(device).eval()
        except Exception as e:  # CXR-BERT ships custom code that some transformers versions cannot load
            log(f"could not load {used} ({e!r}); falling back to clinicalbert")
            used = "clinicalbert"
            enc = TextEncoder(used, freeze=True).to(device).eval()
        (work / f"text_{a.text_model}_model_used.txt").write_text(used)
        log(f"step 4: embedding {present.sum()} indications ({len(set(ind))} unique) with frozen {used}")
        uniq = sorted(set(ind[present]))
        emb = {}
        with torch.no_grad():
            for k in range(0, len(uniq), 256):
                batch = uniq[k:k + 256]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    e = enc(batch, device).pooled.float().cpu().numpy()
                emb.update(zip(batch, e))
        dim = enc.dim
        X = np.zeros((len(ind), dim), np.float16)
        for i, t in enumerate(ind):
            if t:
                X[i] = emb[t]
        np.save(ff, X)
        del enc
    log(f"text: indication present for {present.mean():.1%} of images")
    return np.load(ff, mmap_mode="r"), present


def step_ehr(a, work: Path, m: pd.DataFrame) -> tuple[dict, dict, dict]:
    f = work / f"ehr_window{a.lab_window_h:g}h.pkl"
    info_f = work / f"ehr_window{a.lab_window_h:g}h.json"
    if not f.exists():
        log(f"step 5: EHR at study time (labs within {a.lab_window_h:g} h before the image); reading labevents in chunks")
        e, info = ehr_before_study(a.mimic_iv, m, window_h=a.lab_window_h, log=log)
        e.to_pickle(f)
        info_f.write_text(json.dumps(info, indent=2))
    e = pd.read_pickle(f)
    info = json.loads(info_f.read_text())
    train = (m["split"] == "train").to_numpy()

    def z(v):
        ok = ~np.isnan(v)
        mu, sd = np.nanmean(v[train & ok]) if (train & ok).any() else 0.0, np.nanstd(v[train & ok]) + 1e-6 if (train & ok).any() else 1.0
        return np.where(ok, (v - mu) / sd, 0.0), ok

    age, age_ok = z(e["age"].to_numpy(float))
    sex = np.nan_to_num(e["sex"].to_numpy(float))
    demo = np.stack([age, sex], 1).astype(np.float32)
    demo_ok = age_ok & ~np.isnan(e["sex"].to_numpy(float))
    vals, oks = [], []
    for c in LAB_FEATS:
        v, ok = z(e[c].to_numpy(float))
        vals.append(np.clip(v, -6, 6))
        oks.append(ok)
    labs = np.concatenate([np.stack(vals, 1), np.stack(oks, 1).astype(np.float32)], 1).astype(np.float32)  # values + observed flags
    labs_ok = np.stack(oks, 1).any(1)
    log(f"EHR: demographics present {demo_ok.mean():.1%}, any lab in window {labs_ok.mean():.1%}")
    return {"demo": demo, "labs": labs}, {"demo": demo_ok, "labs": labs_ok}, info


# ------------------------------------------------------------------------------------ step 6-7
def configs(a) -> list[dict]:
    allm = ["image", "text", "demo", "labs"]
    c = [{"name": "image_only", "mods": ["image"], "fusion": "concat", "dropout": 0.0, "group": "baseline"},
         {"name": "text_only", "mods": ["text"], "fusion": "concat", "dropout": 0.0, "group": "baseline"},
         {"name": "ehr_only", "mods": ["demo", "labs"], "fusion": "concat", "dropout": 0.0, "group": "baseline"},
         {"name": "image_text", "mods": ["image", "text"], "fusion": "concat", "dropout": 0.0, "group": "baseline"},
         {"name": "image_ehr", "mods": ["image", "demo", "labs"], "fusion": "concat", "dropout": 0.0, "group": "baseline"}]
    for f in a.fusions:
        for p in a.dropouts:
            c.append({"name": f"{f}_p{p:g}", "mods": allm, "fusion": f, "dropout": float(p), "group": "fusion"})
    return c


def step_fusion(a, m, y, idx, back, Xo, Po, out: Path, device) -> pd.DataFrame:
    from run_stage_bd import train_head

    fdir = out / "fusion"
    fdir.mkdir(parents=True, exist_ok=True)
    cfgs = configs(a)
    drop_sets = {"no_text": ["text"], "no_labs": ["labs"], "no_ehr": ["demo", "labs"], "image_only_inputs": ["text", "demo", "labs"]}
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    P = {k: torch.as_tensor(v, device=device) for k, v in Po.items()} | {"image": torch.ones(len(m), dtype=torch.bool, device=device)}
    base = {k: torch.as_tensor(np.array(v, dtype=np.float32 if k != "text" else np.float16), device=device) for k, v in Xo.items()}
    runs = []

    def run(cfg_list, seed):
        X = base | {"image": torch.as_tensor(np.load(back[seed]["feats"]), device=device)}
        for cfg in cfg_list:
            f = fdir / f"{cfg['name']}_s{seed}.npz"
            if not f.exists():
                t = time.time()
                r = train_head(cfg, X, P, yt, idx, seed, a, device, drop_sets=drop_sets)
                np.savez_compressed(f, test_logits=r["test_logits"].astype(np.float16), val_logits=r["val_logits"].astype(np.float16),
                                    val_auc=r["val_auc"], epochs=r["epochs"], gates=json.dumps(r["gates"]),
                                    **{f"drop_{k}": v.astype(np.float16) for k, v in r["test_logits_drop"].items()})
                log(f"step 6: {cfg['name']} s{seed}: val macro-AUROC {r['val_auc']:.4f} ({time.time() - t:.0f}s)")
            z = np.load(f)
            runs.append({"config": cfg["name"], "seed": seed, "val_auc": float(z["val_auc"]), "gates": json.loads(str(z["gates"]))})
        del X
        torch.cuda.empty_cache() if device.type == "cuda" else None

    for seed in back:
        run(cfgs, seed)
    rdf = pd.DataFrame(runs)
    fus = rdf[rdf.config.isin([c["name"] for c in cfgs if c["group"] == "fusion"])]
    best = fus.groupby("config").val_auc.mean().idxmax()
    bc = next(c for c in cfgs if c["name"] == best)
    loo = [{"name": f"{best}_minus_{mod}", "mods": [x for x in bc["mods"] if x not in grp], "fusion": bc["fusion"],
            "dropout": bc["dropout"], "group": "leave_one_out", "dropped": mod}
           for mod, grp in (("text", ["text"]), ("demo", ["demo"]), ("labs", ["labs"]))]
    for seed in back:
        run(loo, seed)
    rdf = pd.DataFrame(runs)
    rdf.drop(columns=["gates"]).to_csv(out / "tables" / "M1_fusion_runs.csv", index=False)
    return analyse(a, m, y, idx, cfgs + loo, list(back), rdf, best, out)


def analyse(a, m, y, idx, cfgs, seeds, rdf, best, out: Path) -> pd.DataFrame:
    fdir = out / "fusion"
    yt = y[idx["test"]].astype(int)
    pid = m["patient_id"].to_numpy()[idx["test"]]

    def ens(name, key="test_logits"):
        ps = []
        for s in seeds:
            z = np.load(fdir / f"{name}_s{s}.npz")
            if key in z.files:
                ps.append(sigmoid(z[key].astype(np.float32)))
        return np.mean(ps, 0) if ps else None

    base = ens("image_only")
    rows, pv = [], {}
    for c in cfgs:
        pe = ens(c["name"])
        if pe is None:
            continue
        d = paired_macro_auc_diff(yt, pe, base, pid, n_boot=a.n_boot, seed=2)
        sa = [macro_auc(yt, sigmoid(np.load(fdir / f"{c['name']}_s{s}.npz")["test_logits"].astype(np.float32))) for s in seeds]
        r = {"config": c["name"], "group": c["group"], "fusion": c["fusion"], "dropout": c["dropout"], "dropped": c.get("dropped", ""),
             "modalities": "+".join(c["mods"]), "seed_mean_test_auc": float(np.mean(sa)),
             "seed_sd_test_auc": float(np.std(sa, ddof=1)) if len(sa) > 1 else np.nan,
             "val_auc_mean": float(rdf[rdf.config == c["name"]].val_auc.mean()), "ensemble_test_auc": d["auc_a"],
             "ensemble_ci95_low": d["a_ci95_low"], "ensemble_ci95_high": d["a_ci95_high"], "diff_vs_image_only": d["diff"],
             "diff_ci95_low": d["diff_ci95_low"], "diff_ci95_high": d["diff_ci95_high"], "p_boot": d["p_boot"]}
        if c["name"] != "image_only":
            pv[c["name"]] = d["p_boot"]
        for k in ("no_text", "no_labs", "no_ehr", "image_only_inputs"):
            pk = ens(c["name"], f"drop_{k}")
            if pk is not None and "image" in c["mods"]:
                dk = paired_macro_auc_diff(yt, pk, base, pid, n_boot=a.n_boot, seed=3)
                r.update({f"{k}_auc": dk["auc_a"], f"{k}_diff_vs_image_only": dk["diff"], f"{k}_diff_ci95_low": dk["diff_ci95_low"],
                          f"{k}_diff_ci95_high": dk["diff_ci95_high"]})
        g = rdf[rdf.config == c["name"]].gates.tolist()
        if g and g[0]:
            for mod in g[0]:
                r[f"gate_{mod}"] = float(np.mean([x.get(mod, np.nan) for x in g]))
        rows.append(r)
    tab = pd.DataFrame(rows)
    rej = holm_bonferroni(pv)
    tab["holm_significant"] = tab.config.map(lambda c: rej.get(c) if c in rej else None)
    tab["best_by_validation"] = tab.config.eq(best)
    tab.to_csv(out / "tables" / "M2_fusion_summary.csv", index=False)
    try:
        fig(tab, a, out)
    except Exception as e:
        log(f"figure failed: {e!r}")
    return tab


def fig(tab, a, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    fu = tab[tab.group == "fusion"]
    cols = {0.0: "#4C72B0", 0.25: "#DD8452", 0.5: "#55A868"}
    order = [f for f in a.fusions if f in set(fu.fusion)]
    panels = [("", "All inputs available"), ("no_text_", "Text missing at test"), ("image_only_inputs_", "Only the image at test")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (key, title) in zip(axes, panels):
        for k, p in enumerate(sorted(fu.dropout.unique())):
            s = fu[fu.dropout == p].set_index("fusion").reindex(order)
            col = f"{key}diff_vs_image_only"
            if col not in s:
                continue
            x = np.arange(len(order)) + (k - 1) * 0.2
            d, lo, hi = s[col], s[f"{key}diff_ci95_low"], s[f"{key}diff_ci95_high"]
            ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o", ms=3.5, capsize=2, lw=1, color=cols.get(p, "#8C8C8C"),
                        label=f"modality dropout {p:g}")
        ax.axhline(0, color="black", lw=0.6, ls=":")
        ax.set_xticks(range(len(order)), [o.replace("_", "-") for o in order], rotation=30, ha="right")
        ax.set_title(title)
    axes[0].set_ylabel("Macro-AUROC minus image only")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    fig.savefig(out / "figures" / "M_fusion_vs_image_only.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-cxr-jpg", required=True, help="MIMIC-CXR-JPG root (has mimic-cxr-2.0.0-*.csv.gz and files/)")
    ap.add_argument("--reports", required=True, help="mimic-cxr-reports.zip or the extracted reports 'files' folder")
    ap.add_argument("--mimic-iv", required=True, help="MIMIC-IV root (has hosp/patients, labevents, d_labitems)")
    ap.add_argument("--work", required=True, help="local folder for caches and features (large)")
    ap.add_argument("--out", default="results_mimic")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--loss", default="bce", choices=["bce", "weighted_bce"])
    ap.add_argument("--pos-weight-cap", type=float, default=30.0)
    ap.add_argument("--hp-json", default=None, help="summary_hpo.json from notebook 04 to reuse its best setting")
    ap.add_argument("--text-model", default="cxr_bert", choices=["cxr_bert", "clinicalbert", "hashing"])
    ap.add_argument("--lab-window-h", type=float, default=48.0)
    ap.add_argument("--fusions", nargs="+", default=["concat", "gated", "cross_attn", "hierarchical"])
    ap.add_argument("--dropouts", nargs="+", type=float, default=[0.0, 0.25, 0.5])
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--head-patience", type=int, default=4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--head-batch", type=int, default=1024)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-workers", type=int, default=None)
    ap.add_argument("--check-files", action="store_true", help="drop cohort rows whose JPG is missing")
    ap.add_argument("--max-images", type=int, default=None, help="smoke test on a small subset")
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    a = ap.parse_args(argv)
    if dp.on_shared_platform():
        raise SystemExit("Refusing to run: MIMIC data must not be processed on Kaggle/Colab or other shared platforms (PhysioNet DUA).")
    work, out = Path(a.work), Path(a.out)
    for d in (work, out / "tables", out / "figures"):
        d.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", device)
    m = step_cohort(a, work)
    y = m[[f"y_{f}" for f in CHEXPERT_14]].to_numpy().astype(np.float32)
    split = m["split"].to_numpy()
    idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
    log(f"splits: { {k: len(v) for k, v in idx.items()} }; label prevalence (train) {dict(zip(CHEXPERT_14, y[idx['train']].mean(0).round(3)))}")
    cache = step_cache(a, work, m)
    back = step_backbones(a, work, m, y, idx, cache, device)
    text, text_ok = step_text(a, work, m, device)
    ehr, ehr_ok, ehr_info = step_ehr(a, work, m)
    X = {"text": np.asarray(text), **ehr}
    P = {"text": text_ok, **ehr_ok}
    summary = {"cohort": {k: int(len(v)) for k, v in idx.items()}, "ehr": ehr_info, "backbones": {s: b["metrics"] for s, b in back.items()},
               "text_present": float(text_ok.mean())}
    try:
        tab = step_fusion(a, m, y, idx, back, X, P, out, device)
        summary["fusion"] = tab.round(4).to_dict("records")
    except Exception as e:
        log(f"fusion failed: {e!r}")
        traceback.print_exc()
        summary["fusion_error"] = repr(e)
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_mimic_stage_b.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
