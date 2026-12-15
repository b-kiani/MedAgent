"""Post-training analysis for the open-data experiment suite.

Reads results/runs/<encoder>_s<seed>/preds.npz (logits for val / NIH test / IU external) and writes
tables (CSV), a summary JSON and figures (PNG, 400 dpi, journal widths 3.5 / 7.2 in).
Every number written here is computed from those prediction files; nothing is entered by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

from .metrics import bootstrap_ci, delong_test, expected_calibration_error, holm_bonferroni, risk_coverage

NIH_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
              "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
# IU (shared label space) <- NIH output(s); Lung Lesion takes max(Mass, Nodule)
IU_FROM_NIH = {"Atelectasis": ["Atelectasis"], "Cardiomegaly": ["Cardiomegaly"], "Pleural Effusion": ["Effusion"],
               "Lung Opacity": ["Infiltration"], "Lung Lesion": ["Mass", "Nodule"], "Pneumonia": ["Pneumonia"],
               "Pneumothorax": ["Pneumothorax"], "Consolidation": ["Consolidation"], "Edema": ["Edema"],
               "Emphysema": ["Emphysema"], "Fibrosis": ["Fibrosis"], "Pleural Other": ["Pleural_Thickening"],
               "Hernia": ["Hernia"]}
PRETTY = {"Pleural_Thickening": "Pleural thickening"}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def nih_label_matrix(raw: pd.Series) -> np.ndarray:
    sets = raw.fillna("").str.split("|").map(lambda xs: {x.strip() for x in xs})
    return np.array([[int(l in s) for l in NIH_LABELS] for s in sets], dtype=np.int8)


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mean AUROC over the columns that hold both classes (rank formula; equals roc_auc_score)."""
    cols = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    if not cols:
        raise ValueError("no column holds both classes")
    return float(np.mean(auc_cols(y, p, cols)))


def auc_cols(y: np.ndarray, p: np.ndarray, cols) -> np.ndarray:
    """AUROC of each column in `cols` (Mann-Whitney U with average ranks, equal to roc_auc_score);
    NaN where a column lacks positives or negatives."""
    cols = list(cols)
    yy = np.asarray(y)[:, cols].astype(bool)
    r = stats.rankdata(np.asarray(p)[:, cols], axis=0)
    n1 = yy.sum(0).astype(np.float64)
    n0 = len(yy) - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((r * yy).sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a[(n1 == 0) | (n0 == 0)] = np.nan
    return a


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if y.min() == y.max():
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 1e-6, 1 - 1e-6))


def per_label_auc(y, p, names):
    return {n: (float(roc_auc_score(y[:, j], p[:, j])) if 0 < y[:, j].sum() < len(y) else np.nan) for j, n in enumerate(names)}


# ----------------------------------------------------------------------------------- loading
def load_runs(run_root: Path) -> dict:
    runs = {}
    for d in sorted(Path(run_root).glob("*_s*")):
        f = d / "preds.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        enc, seed = d.name.rsplit("_s", 1)
        runs[(enc, int(seed))] = {k: z[k] for k in z.files}
        mfile = d / "metrics.json"
        runs[(enc, int(seed))]["meta"] = json.loads(mfile.read_text()) if mfile.exists() else {}
    return runs


def ensemble(runs: dict, enc: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean probability across seeds and the across-seed SD (epistemic proxy)."""
    ps = np.stack([sigmoid(v[f"{split}_logits"]) for (e, s), v in runs.items() if e == enc])
    return ps.mean(0), (ps.std(0) if len(ps) > 1 else np.zeros_like(ps[0]))


# ----------------------------------------------------------------------------------- figures
def style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "xtick.direction": "out", "ytick.direction": "out",
    })


PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974"]


# ----------------------------------------------------------------------------------- main analysis
def analyze(out_dir: Path, test_meta: pd.DataFrame, n_boot: int = 1000, seed: int = 0, min_group: int = 200,
            runs_dir: Path | None = None, fair_min_pos: int = 10) -> dict:
    """test_meta: NIH test rows (in prediction order) with patient_id, sex, age.
    runs_dir: where <encoder>_s<seed>/preds.npz live (default out_dir/runs; may be read-only)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    out_dir = Path(out_dir)
    tables, figs = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    runs = load_runs(Path(runs_dir) if runs_dir else out_dir / "runs")
    if not runs:
        raise RuntimeError("no completed runs to analyse")
    any_run = next(iter(runs.values()))
    y_val, y_test = any_run["val_y"].astype(int), any_run["test_y"].astype(int)
    pid = test_meta["patient_id"].to_numpy()
    encoders = sorted({e for e, _ in runs})
    summary: dict = {"n_runs": len(runs), "encoders": encoders,
                     "seeds": sorted({s for _, s in runs}), "n_test_images": int(len(y_test)),
                     "n_test_patients": int(pd.Series(pid).nunique()), "n_val_images": int(len(y_val))}

    # ---- 1. encoder comparison (per-seed + seed ensemble with patient-level bootstrap CI)
    rows, ens = [], {}
    for enc in encoders:
        seeds = sorted(s for e, s in runs if e == enc)
        per_seed = [macro_auc(y_test, sigmoid(runs[(enc, s)]["test_logits"])) for s in seeds]
        p_ens, sd_ens = ensemble(runs, enc, "test")
        pv, _ = ensemble(runs, enc, "val")
        ens[enc] = {"test": p_ens, "test_sd": sd_ens, "val": pv}
        pt, lo, hi = bootstrap_ci(macro_auc, y_test, p_ens, groups=pid, n_boot=n_boot, seed=seed)
        gpu_h = sum(runs[(enc, s)]["meta"].get("train_seconds", 0) for s in seeds) / 3600
        rows.append({"encoder": enc, "n_seeds": len(seeds), "seed_mean_macro_auroc": np.mean(per_seed),
                     "seed_sd_macro_auroc": np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan,
                     "ensemble_macro_auroc": pt, "ensemble_ci95_low": lo, "ensemble_ci95_high": hi,
                     "per_seed": per_seed, "train_hours_total": gpu_h})
    enc_df = pd.DataFrame(rows).sort_values("ensemble_macro_auroc", ascending=False)
    enc_df.drop(columns="per_seed").to_csv(tables / "T1_encoder_comparison_nih_test.csv", index=False)
    best = enc_df.iloc[0]["encoder"]
    summary["best_encoder"] = best
    summary["encoder_table"] = enc_df.drop(columns="per_seed").round(4).to_dict("records")

    # per-label AUROC table (ensembles)
    pl = pd.DataFrame({enc: per_label_auc(y_test, ens[enc]["test"], NIH_LABELS) for enc in encoders}).T
    pl.to_csv(tables / "T2_per_label_auroc_nih_test.csv")

    # ---- 2. DeLong: best vs each other encoder, per label; Holm across all comparisons
    pvals, dl_rows = {}, []
    for enc in encoders:
        if enc == best:
            continue
        for j, lab in enumerate(NIH_LABELS):
            if not 0 < y_test[:, j].sum() < len(y_test):
                continue
            r = delong_test(y_test[:, j], ens[best]["test"][:, j], ens[enc]["test"][:, j])
            key = f"{enc}|{lab}"
            pvals[key] = r["p_value"]
            dl_rows.append({"comparison": f"{best} vs {enc}", "label": lab, **r})
    rej = holm_bonferroni(pvals) if pvals else {}
    dl = pd.DataFrame(dl_rows)
    if len(dl):
        dl["holm_significant"] = [rej[f"{c.split(' vs ')[1]}|{l}"] for c, l in zip(dl["comparison"], dl["label"])]
        dl.to_csv(tables / "T3_delong_best_vs_others.csv", index=False)
        summary["delong_significant_after_holm"] = int(dl["holm_significant"].sum())
        summary["delong_comparisons"] = int(len(dl))

    # paired bootstrap of macro-AUROC difference best - each other
    diffs = []
    rng = np.random.default_rng(seed)
    uniq = np.unique(pid)
    idx_by = pd.Series(np.arange(len(pid))).groupby(pid).apply(np.array).to_dict()
    for enc in encoders:
        if enc == best:
            continue
        d0 = macro_auc(y_test, ens[best]["test"]) - macro_auc(y_test, ens[enc]["test"])
        bs = []
        for _ in range(min(n_boot, 500)):
            ix = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq))])
            try:
                bs.append(macro_auc(y_test[ix], ens[best]["test"][ix]) - macro_auc(y_test[ix], ens[enc]["test"][ix]))
            except ValueError:
                pass
        diffs.append({"comparison": f"{best} - {enc}", "delta_macro_auroc": d0,
                      "ci95_low": np.percentile(bs, 2.5), "ci95_high": np.percentile(bs, 97.5)})
    pd.DataFrame(diffs).to_csv(tables / "T4_macro_auroc_difference.csv", index=False)
    summary["macro_auroc_differences"] = pd.DataFrame(diffs).round(4).to_dict("records")

    # ---- 3. external validation on IU (frontal), shared labels with >= 20 positives
    y_iu = any_run.get("iu_y")
    if y_iu is not None and len(y_iu):
        iu_names = list(any_run["iu_label_names"])
        ext_rows = []
        for enc in encoders:
            p_iu, _ = ensemble(runs, enc, "iu")
            for tgt, srcs in IU_FROM_NIH.items():
                if tgt not in iu_names:
                    continue
                yj = y_iu[:, iu_names.index(tgt)].astype(int)
                if yj.sum() < 20 or (len(yj) - yj.sum()) < 20:
                    continue
                pj = p_iu[:, [NIH_LABELS.index(s) for s in srcs]].max(1)
                ext_rows.append({"encoder": enc, "iu_label": tgt, "n_pos": int(yj.sum()), "n": int(len(yj)),
                                 "auroc": roc_auc_score(yj, pj)})
        ext = pd.DataFrame(ext_rows)
        if len(ext):
            ext.to_csv(tables / "T5_external_iu_auroc.csv", index=False)
            summary["external_iu_macro_auroc"] = ext.groupby("encoder")["auroc"].mean().round(4).to_dict()
            summary["external_iu_labels"] = sorted(ext["iu_label"].unique().tolist())

    # ---- 4. calibration: per-label temperature scaling fitted on validation
    from scipy.optimize import minimize_scalar

    def nll(t, z, y):
        p = sigmoid(z / t)
        return -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))

    zb_val = np.log(ens[best]["val"] + 1e-7) - np.log(1 - ens[best]["val"] + 1e-7)
    zb_test = np.log(ens[best]["test"] + 1e-7) - np.log(1 - ens[best]["test"] + 1e-7)
    temps = np.array([minimize_scalar(nll, bounds=(0.05, 20), args=(zb_val[:, j], y_val[:, j]), method="bounded").x
                      for j in range(len(NIH_LABELS))])
    p_ts = sigmoid(zb_test / temps)
    cal = pd.DataFrame({"label": NIH_LABELS, "temperature": temps,
                        "ece_before": [expected_calibration_error(y_test[:, j], ens[best]["test"][:, j]) for j in range(len(NIH_LABELS))],
                        "ece_after": [expected_calibration_error(y_test[:, j], p_ts[:, j]) for j in range(len(NIH_LABELS))]})
    cal.to_csv(tables / "T6_calibration_best_encoder.csv", index=False)
    summary["calibration_best"] = {"macro_ece_before": float(cal.ece_before.mean()), "macro_ece_after": float(cal.ece_after.mean())}

    # ---- 5. fairness: subgroup macro-AUROC (sex, age band) for every encoder.
    # Each non-reference group is compared with a reference group as a SIGNED difference
    # (group - reference) with a patient-level percentile bootstrap CI.
    # The macro average is taken over a FIXED label set per attribute: labels with at least
    # `fair_min_pos` positive and negative images in every group of that attribute. A bootstrap
    # replicate in which any of those labels lacks a class in any group is discarded (counted in
    # n_boot_ok), so every replicate averages the same labels as the point estimate.
    # History: v1 bootstrapped the range max-min (interval cannot contain 0). v2 (re-analysis run 1)
    # let the label set vary between replicates: a rare label dropping out of a small group's resample
    # moved its macro-AUROC, giving one-sided intervals (e.g. <40 upper limits near +0.025 whatever the
    # estimate). Both superseded.
    age = np.array(pd.to_numeric(test_meta["age"], errors="coerce"), dtype=np.float64, copy=True)
    age[(age < 0) | (age > 100)] = np.nan  # NIH metadata holds a few implausible ages (e.g. 148): unknown
    groups = {"sex": (test_meta["sex"].fillna("U").astype(str).to_numpy(), "F"),
              "age": (np.where(np.isnan(age), "U", np.where(age < 40, "<40", np.where(age < 60, "40-59", ">=60"))), ">=60")}
    if "view" in test_meta:  # acquisition: AP (bedside, sicker patients) vs PA (ambulatory)
        v = test_meta["view"].fillna("U").astype(str).str.upper().to_numpy()
        groups["view"] = (np.where(np.isin(v, ["AP", "PA"]), v, "U"), "PA")
    L = len(NIH_LABELS)
    fair_rows, fair_lab_rows, fair_sets = [], [], {}
    rng_f = np.random.default_rng(seed + 7)
    for gname, (g, ref) in groups.items():
        levels = [lv for lv in pd.unique(g) if lv != "U" and (g == lv).sum() > min_group]
        if ref not in levels or len(levels) < 2:
            continue
        masks = {lv: g == lv for lv in levels}
        cols = [j for j in range(L) if all(min(y_test[masks[lv], j].sum(), (y_test[masks[lv], j] == 0).sum()) >= fair_min_pos
                                           for lv in levels)]
        if not cols:
            continue
        fair_sets[gname] = {"labels_used": [NIH_LABELS[j] for j in cols],
                            "labels_excluded": [NIH_LABELS[j] for j in range(L) if j not in cols],
                            "min_pos_per_group": fair_min_pos}
        # the same patient resamples for every encoder (paired across encoders)
        draws = [np.concatenate([idx_by[u] for u in rng_f.choice(uniq, len(uniq))]) for _ in range(n_boot)]
        for enc in encoders:
            p_enc = ens[enc]["test"]
            per_lab = {lv: auc_cols(y_test[masks[lv]], p_enc[masks[lv]], range(L)) for lv in levels}
            aucs = {lv: float(np.mean(per_lab[lv][cols])) for lv in levels}
            for lv in levels:
                for j in range(L):
                    fair_lab_rows.append({"encoder": enc, "attribute": gname, "group": lv, "label": NIH_LABELS[j],
                                          "n_pos": int(y_test[masks[lv], j].sum()), "auroc": per_lab[lv][j],
                                          "in_macro_set": j in cols})
            bs = {lv: [] for lv in levels if lv != ref}
            for ix in draws:
                gi, yi, pi = g[ix], y_test[ix], p_enc[ix]
                m = {lv: auc_cols(yi[gi == lv], pi[gi == lv], cols) for lv in levels}
                if any(np.isnan(v).any() for v in m.values()):
                    continue
                for lv in bs:
                    bs[lv].append(m[lv].mean() - m[ref].mean())
            for lv in levels:
                d = None if lv == ref else aucs[lv] - aucs[ref]
                b = np.array(bs.get(lv, []))
                fair_rows.append({"encoder": enc, "attribute": gname, "group": lv, "reference": ref,
                                  "n_images": int(masks[lv].sum()), "n_patients": int(pd.Series(pid[masks[lv]]).nunique()),
                                  "n_labels": len(cols), "macro_auroc": aucs[lv], "diff_vs_reference": d,
                                  "diff_ci95_low": float(np.percentile(b, 2.5)) if len(b) else None,
                                  "diff_ci95_high": float(np.percentile(b, 97.5)) if len(b) else None,
                                  "n_boot_ok": int(len(b))})
    fair = pd.DataFrame(fair_rows)
    fair.to_csv(tables / "T7_subgroup_auroc.csv", index=False)
    pd.DataFrame(fair_lab_rows).to_csv(tables / "T7b_subgroup_auroc_by_label.csv", index=False)
    summary["fairness"] = fair.round(4).to_dict("records")
    summary["fairness_label_sets"] = fair_sets

    # ---- 6. selective prediction (QA-agent deferral): Youden thresholds from validation
    thr = np.array([youden_threshold(y_val[:, j], ens[best]["val"][:, j]) for j in range(len(NIH_LABELS))])
    p_b, sd_b = ens[best]["test"], ens[best]["test_sd"]
    # seed disagreement on the logit scale: SD of the seeds' logits. Unlike the SD of probabilities it does
    # not shrink just because a probability is near 0 (most findings of most cases), so it measures
    # disagreement rather than "the prediction is a confident negative".
    zl_seeds = np.stack([runs[(e, s)]["test_logits"].astype(np.float64) for (e, s) in runs if e == best])
    sd_logit = zl_seeds.std(0)
    correct = ((p_b >= thr) == (y_test == 1)).ravel()
    z = np.log(p_b + 1e-7) - np.log(1 - p_b + 1e-7)
    zt = np.log(thr + 1e-7) - np.log(1 - thr + 1e-7)
    conf_margin = np.abs(z - zt).ravel()
    conf_ens = -sd_b.ravel()
    conf_ens_logit = -sd_logit.ravel()
    conf_comb = (np.abs(z - zt) / (1 + 10 * sd_b)).ravel()
    sel_rows, curves = [], {}
    for name, conf in [("margin to threshold", conf_margin), ("seed disagreement (probability SD)", conf_ens),
                       ("seed disagreement (logit SD)", conf_ens_logit), ("margin / disagreement", conf_comb)]:
        cov, risk, aurc = risk_coverage(correct, conf)
        curves[name] = (cov, risk)
        i80 = np.searchsorted(cov, 0.8)
        sel_rows.append({"confidence": name, "aurc": aurc, "error_full_coverage": float(1 - correct.mean()),
                         "error_at_80pct_coverage": float(risk[min(i80, len(risk) - 1)])})
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(tables / "T8_selective_prediction.csv", index=False)
    summary["selective_prediction"] = sel.round(5).to_dict("records")
    summary["thresholds_youden_val"] = dict(zip(NIH_LABELS, np.round(thr, 4).tolist()))
    summary["thresholds_youden_val_full"] = dict(zip(NIH_LABELS, thr.tolist()))  # unrounded, for re-use

    # ----------------------------------------------------------------------------- figures
    # F1: encoder comparison, per-seed points + mean tick
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    order = enc_df["encoder"].tolist()
    for i, enc in enumerate(order):
        vals = enc_df.set_index("encoder").loc[enc, "per_seed"]
        xs = i + np.random.default_rng(i).uniform(-0.08, 0.08, len(vals))
        col = "#C44E52" if enc == best else "#8C8C8C"
        ax.scatter(xs, vals, s=14, color=col, alpha=0.8, zorder=3, linewidths=0)
        ax.hlines(np.mean(vals), i - 0.25, i + 0.25, color=col, lw=1.6, zorder=4)
    ax.set_xticks(range(len(order)), [o.replace("_", "-") for o in order], rotation=30, ha="right")
    ax.set_ylabel("Macro AUROC, NIH test (14 findings)")
    ax.set_title(f"{best.replace('_', '-')} ranks first across seeds")
    ax.margins(x=0.08, y=0.15)
    fig.savefig(figs / "F1_encoder_comparison.png")
    plt.close(fig)

    # F2: per-label AUROC heatmap (encoders x labels)
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(encoders) + 1.2))
    mat = pl.loc[order, NIH_LABELS].to_numpy()
    im = ax.imshow(mat, cmap="viridis", vmin=np.nanmin(mat), vmax=np.nanmax(mat), aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < np.nanmean(mat) else "black")
    ax.set_xticks(range(len(NIH_LABELS)), [PRETTY.get(l, l) for l in NIH_LABELS], rotation=35, ha="right")
    ax.set_yticks(range(len(order)), [o.replace("_", "-") for o in order])
    ax.set_title("Per-finding AUROC (seed ensembles), NIH official test split")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("AUROC")
    fig.savefig(figs / "F2_per_label_auroc_heatmap.png")
    plt.close(fig)

    # F3: reliability diagram (pooled labels) before / after temperature scaling
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    bins = np.linspace(0, 1, 16)
    for p, lab, col in [(ens[best]["test"], f"uncalibrated (ECE {cal.ece_before.mean():.3f})", "#8C8C8C"),
                        (p_ts, f"temperature-scaled (ECE {cal.ece_after.mean():.3f})", "#C44E52")]:
        pf, yf = p.ravel(), y_test.ravel()
        ib = np.clip(np.digitize(pf, bins) - 1, 0, 14)
        mp = [pf[ib == b].mean() for b in range(15) if (ib == b).sum() > 50]
        my = [yf[ib == b].mean() for b in range(15) if (ib == b).sum() > 50]
        ax.plot(mp, my, "o-", ms=3, lw=1.2, color=col, label=lab)
    ax.plot([0, 1], [0, 1], ls=":", color="black", lw=0.8)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Calibration of {best.replace('_', '-')}, all findings pooled")
    ax.legend(loc="upper left")
    fig.savefig(figs / "F3_reliability.png")
    plt.close(fig)

    # F4: risk-coverage curves
    fig, ax = plt.subplots(figsize=(3.5, 3.4))
    for (name, (cov, risk)), col, ls in zip(curves.items(), ["#8C8C8C", "#4C72B0", "#4C72B0", "#C44E52"],
                                            ["-", "-", "--", "-"]):
        keep = cov >= 0.01  # the first 1% of coverage rests on too few decisions to read
        step = max(1, keep.sum() // 2000)
        ax.plot(cov[keep][::step], risk[keep][::step], lw=1.3, color=col, ls=ls, label=name)
    ax.axvline(0.8, color="black", lw=0.6, ls=":")
    ax.set_xlabel("Coverage (fraction of finding decisions kept)")
    ax.set_ylabel("Error rate on kept decisions")
    ax.set_title("Error of kept decisions by deferral signal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.0, handlelength=1.6)
    fig.savefig(figs / "F4_risk_coverage.png")
    plt.close(fig)

    # F5: subgroup differences (group - reference) with patient-level bootstrap 95% CIs
    if len(fair) == 0:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        return summary
    comps = fair[fair.diff_vs_reference.notna()]
    panels = [(a_, t_) for a_, t_ in [("sex", "Male minus female"), ("age", "Age band minus >=60 y"),
                                       ("view", "AP minus PA view")] if a_ in set(comps.attribute)]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.7), sharey=True, gridspec_kw={"wspace": 0.15},
                             squeeze=False)
    axes = axes[0]
    for ax, (attr, title) in zip(axes, panels):
        sub = comps[comps.attribute == attr]
        lv_list = sorted(sub.group.unique(), key=lambda v: {"<40": 0, "40-59": 1, "M": 0}.get(v, 9))
        for k, lv in enumerate(lv_list):
            r = sub[sub.group == lv].set_index("encoder").reindex(order)
            x = np.arange(len(order)) + (k - (len(lv_list) - 1) / 2) * 0.22
            ax.errorbar(x, r.diff_vs_reference, yerr=[(r.diff_vs_reference - r.diff_ci95_low).clip(lower=0),
                                                      (r.diff_ci95_high - r.diff_vs_reference).clip(lower=0)],
                        fmt="o", ms=4, lw=1, capsize=2, color=PALETTE[k], label=lv if attr == "age" else None, zorder=3)
        ax.axhline(0, color="black", lw=0.6, ls=":")
        ax.set_xticks(range(len(order)), [o.replace("_", "-") for o in order], rotation=30, ha="right")
        ax.set_title(title)
        if attr == "age":
            ax.legend(loc="lower right", ncol=len(lv_list), title=None)
        ax.margins(y=0.15)
    axes[0].set_ylabel("Difference in macro AUROC")
    fig.savefig(figs / "F5_subgroup_auroc.png")
    plt.close(fig)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def write_dashboard(out_dir: Path, md_path: Path, runs_dir: Path | None = None) -> None:
    """experiments_dashboard.md from run metadata (no hand-entered numbers)."""
    lines = ["# Experiments dashboard", "", "Generated from results/runs/*/metrics.json.", "",
             "| Run | Encoder | Seed | Epochs run | Best val macro-AUROC | Test macro-AUROC | Train time (min) | GPUs |",
             "|---|---|---|---|---|---|---|---|"]
    for d in sorted((Path(runs_dir) if runs_dir else Path(out_dir) / "runs").glob("*_s*")):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        lines.append(f"| {d.name} | {m.get('encoder')} | {m.get('seed')} | {m.get('epochs_run')} | "
                     f"{m.get('best_val_macro_auroc', float('nan')):.4f} | {m.get('test_macro_auroc', float('nan')):.4f} | "
                     f"{m.get('train_seconds', 0) / 60:.1f} | {m.get('n_gpus')} |")
    md_path.write_text("\n".join(lines) + "\n")
