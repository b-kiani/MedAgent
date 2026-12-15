"""Evaluation: discrimination, calibration, selective prediction, statistical tests.

- per-label and macro AUROC / AUPRC, F1 at a chosen threshold, accuracy, precision, recall
- expected calibration error (ECE), Brier score
- risk-coverage curve and AURC for abstaining agents
- patient-level bootstrap confidence intervals
- DeLong test for paired AUROC comparison (model A vs model B on the same cases)
- segmentation: Dice, IoU, 95th-percentile Hausdorff distance
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)


def multilabel_report(y: np.ndarray, p: np.ndarray, names: list[str], thr: float | np.ndarray = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    thr = np.broadcast_to(np.asarray(thr, dtype=float), (p.shape[1],))
    out: dict = {"per_label": {}}
    aucs, aps = [], []
    for j, n in enumerate(names):
        if y[:, j].min() == y[:, j].max():
            continue  # label absent/constant in this split
        auc = roc_auc_score(y[:, j], p[:, j])
        ap = average_precision_score(y[:, j], p[:, j])
        yhat = (p[:, j] >= thr[j]).astype(int)
        out["per_label"][n] = {
            "auroc": auc, "auprc": ap, "prevalence": float(y[:, j].mean()),
            "f1": f1_score(y[:, j], yhat, zero_division=0),
            "precision": precision_score(y[:, j], yhat, zero_division=0),
            "recall": recall_score(y[:, j], yhat, zero_division=0),
            "accuracy": float((yhat == y[:, j]).mean()),
            "ece": expected_calibration_error(y[:, j], p[:, j]),
        }
        aucs.append(auc)
        aps.append(ap)
    out["macro_auroc"] = float(np.mean(aucs)) if aucs else float("nan")
    out["macro_auprc"] = float(np.mean(aps)) if aps else float("nan")
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def risk_coverage(correct: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Selective prediction: sort by confidence, report risk (error rate) at each coverage; AURC."""
    order = np.argsort(-confidence)
    err = 1 - np.asarray(correct, dtype=float)[order]
    n = len(err)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return coverage, risk, float(np.trapezoid(risk, coverage))


def bootstrap_ci(metric_fn, y: np.ndarray, p: np.ndarray, groups: np.ndarray | None = None,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate + percentile CI; resamples patients (groups) when given, to respect clustering."""
    rng = np.random.default_rng(seed)
    point = metric_fn(y, p)
    if groups is None:
        groups = np.arange(len(y))
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        gs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        try:
            vals.append(metric_fn(y[idx], p[idx]))
        except ValueError:
            continue
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


# ---------------- DeLong (Sun & Xu 2014 fast implementation) ----------------
def _midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int):
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx, sy = np.cov(v01), np.cov(v10)
    return aucs, sx / m + sy / n


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict:
    """Two-sided DeLong test for two correlated ROC AUCs on the same cases."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    preds = np.vstack([p_a, p_b])[:, order]
    aucs, cov = _fast_delong(preds, m)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z),
            "p_value": float(2 * stats.norm.sf(abs(z)))}


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, reject, stop = len(items), {}, False
    for i, (k, pv) in enumerate(items):
        if not stop and pv <= alpha / (m - i):
            reject[k] = True
        else:
            stop = True
            reject[k] = False
    return reject


# ---------------- segmentation ----------------
def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def hd95(a: np.ndarray, b: np.ndarray, spacing: tuple[float, ...] | None = None) -> float:
    from scipy.ndimage import binary_erosion, distance_transform_edt

    a, b = a.astype(bool), b.astype(bool)
    if not a.any() or not b.any():
        return float("inf") if a.any() != b.any() else 0.0
    sa = a ^ binary_erosion(a)
    sb = b ^ binary_erosion(b)
    da = distance_transform_edt(~sb, sampling=spacing)[sa]
    db = distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


# ---------------- fast patient-level bootstrap of (macro) AUROC ----------------
class WeightedAUC:
    """AUROC per column under integer sample weights, in O(n) per call after one sort.

    A patient-level bootstrap replicate is the original sample with each image weighted by how many
    times its patient was drawn, so AUROC under those weights equals AUROC on the resampled data
    (Mann-Whitney U with ties counted as 1/2). Scores are sorted once at construction.
    """

    def __init__(self, y: np.ndarray, p: np.ndarray):
        y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
        if y.ndim == 1:
            y, p = y[:, None], p[:, None]
        self.cols = []
        for j in range(y.shape[1]):
            order = np.argsort(p[:, j], kind="mergesort")
            ps = p[order, j]
            starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]  # first index of each tied-score group
            self.cols.append((order, y[order, j].astype(np.float64), starts))

    def __call__(self, w: np.ndarray | None = None) -> np.ndarray:
        out = np.empty(len(self.cols))
        for j, (order, ys, starts) in enumerate(self.cols):
            ws = np.ones(len(order)) if w is None else np.asarray(w, dtype=np.float64)[order]
            gp = np.add.reduceat(ws * ys, starts)
            gn = np.add.reduceat(ws * (1.0 - ys), starts)
            tp, tn = gp.sum(), gn.sum()
            if tp <= 0 or tn <= 0:
                out[j] = np.nan
                continue
            below = np.cumsum(gn) - gn
            out[j] = float((gp * (below + 0.5 * gn)).sum() / (tp * tn))
        return out


def patient_boot_weights(groups: np.ndarray, n_boot: int, seed: int = 0):
    """Yield per-image weights for patient-level bootstrap replicates (multiplicity of each image's patient)."""
    _, inv = np.unique(groups, return_inverse=True)
    n_pat = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)
        yield counts[inv].astype(np.float64)


def paired_macro_auc_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, groups: np.ndarray,
                          n_boot: int = 1000, seed: int = 0, cols=None) -> dict:
    """Macro-AUROC of a and b, their difference a - b, patient-level percentile CI and two-sided bootstrap p."""
    if cols is None:  # columns with both classes in the full sample
        cols = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    cols = list(cols)
    fa, fb = WeightedAUC(y[:, cols], pa[:, cols]), WeightedAUC(y[:, cols], pb[:, cols])
    a0, b0 = float(np.nanmean(fa())), float(np.nanmean(fb()))
    ds, a_s = [], []
    for w in patient_boot_weights(groups, n_boot, seed):
        aa, bb = fa(w), fb(w)
        if np.isnan(aa).any() or np.isnan(bb).any():
            continue
        a_s.append(aa.mean())
        ds.append(aa.mean() - bb.mean())
    ds, a_s = np.array(ds), np.array(a_s)
    q = (lambda v, pct: float(np.percentile(v, pct)) if len(v) else np.nan)
    p = float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))) if len(ds) else np.nan
    return {"auc_a": a0, "auc_b": b0, "diff": a0 - b0, "n_cols": len(cols),
            "a_ci95_low": q(a_s, 2.5), "a_ci95_high": q(a_s, 97.5),
            "diff_ci95_low": q(ds, 2.5), "diff_ci95_high": q(ds, 97.5),
            "p_boot": p, "n_boot_ok": int(len(ds))}
