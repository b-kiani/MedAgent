"""Evaluate the agent team's QA deferral on saved predictions (no images, no GPU).

Perception = seed-ensemble probabilities. Each finding's probability is re-centred in logit space so
that its validation (Youden) threshold maps to 0.5:  q = sigmoid(logit(p) - logit(thr)).
A finding is "uncertain" when |logit(p) - logit(thr)| < delta, i.e. its odds are within a factor
exp(delta) of the threshold odds; the QA agent's abstain band is therefore (sigmoid(-delta), sigmoid(delta)),
and a case is deferred when any finding is uncertain.

delta is chosen on the VALIDATION split so that a pre-specified fraction of validation cases is deferred
(primary operating point: 20%), then applied unchanged to the test split; other target fractions form a
sensitivity sweep. A fixed delta chosen by hand (e.g. ln 2) defers almost every case when there are 14
findings, because at least one finding of a typical case lies near its threshold.

Version 1 of this step (Kaggle run of 8 Dec 2026) re-centred linearly, q = 0.5 + (p - thr). Because both
p and thr are mostly below 0.15 on NIH ChestX-ray14, nearly every q fell inside (0.35, 0.65) and the QA
agent deferred all 500 cases. That result is an artefact of the mapping and is superseded by this module.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from .orchestrator import Case, build_default_team

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def recentre(p: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Logit-space shift that maps each label's threshold to 0.5 (monotone, keeps the ranking)."""
    return 1.0 / (1.0 + np.exp(-(_logit(p) - _logit(thr))))


def case_margin(p: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Smallest |logit(p) - logit(thr)| over findings: how close a case's most borderline finding is."""
    return np.abs(_logit(p) - _logit(thr)).min(1)


def delta_for_target(p_val: np.ndarray, thr: np.ndarray, target: float) -> float:
    """delta such that `target` of validation cases have a finding with |z| < delta (so are deferred)."""
    return float(np.quantile(case_margin(p_val, thr), target))


def compare_deferral_rules(correct: np.ndarray, scores_test: dict, scores_val: dict, groups: np.ndarray,
                           target: float = 0.2, n_boot: int = 1000, seed: int = 3) -> pd.DataFrame:
    """Case-level deferral rules compared at one validation-chosen deferral rate, on the full test split.

    correct: (N, L) boolean, test binary calls (p >= validation threshold) equal to the labels.
    scores_*: {rule name: (N,) or (M,) case uncertainty, higher = more uncertain}. For each rule the cut-off
    is the (1 - target) quantile of its validation scores; test cases at or above it are deferred. Reports
    test deferral, accuracy of accepted cases and the gain over random deferral (whose accepted accuracy
    equals the overall accuracy), for mean per-finding accuracy and for "all findings correct", with
    patient-level percentile bootstrap 95% CIs (cut-offs held fixed).
    """
    acc_case, all_case = correct.mean(1), correct.all(1)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = pd.Series(np.arange(len(groups))).groupby(inv).apply(np.array).to_list()
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n_boot)]

    def stats_for(defer, ix=None):
        ix = np.arange(len(defer)) if ix is None else ix
        d, a, c = defer[ix], acc_case[ix], all_case[ix]
        if d.all() or not d.any():
            return None
        return (a[~d].mean() - a.mean(), c[~d].mean() - c.mean())

    rows = []
    for name, s in scores_test.items():
        cut = float(np.quantile(scores_val[name], 1 - target))
        defer = s >= cut
        g0 = stats_for(defer) or (np.nan, np.nan)  # NaN when a rule defers all or none of the test cases
        bs = np.array([v for v in (stats_for(defer, ix) for ix in draws) if v is not None]).reshape(-1, 2)
        q = (lambda k, pct: float(np.percentile(bs[:, k], pct)) if len(bs) else np.nan)
        mean_or_nan = (lambda v: float(v.mean()) if len(v) else np.nan)
        rows.append({"rule": name, "target_validation_deferral": target, "test_deferred_fraction": float(defer.mean()),
                     "overall_mean_label_accuracy": float(acc_case.mean()),
                     "accepted_mean_label_accuracy": mean_or_nan(acc_case[~defer]),
                     "deferred_mean_label_accuracy": mean_or_nan(acc_case[defer]),
                     "gain_mean_label_accuracy": float(g0[0]),
                     "gain_ci95_low": q(0, 2.5), "gain_ci95_high": q(0, 97.5),
                     "overall_all_correct": float(all_case.mean()), "accepted_all_correct": mean_or_nan(all_case[~defer]),
                     "gain_all_correct": float(g0[1]),
                     "gain_all_correct_ci95_low": q(1, 2.5), "gain_all_correct_ci95_high": q(1, 97.5),
                     "n_cases": int(len(defer)), "n_boot_ok": int(len(bs))})
    return pd.DataFrame(rows)


def qa_evaluate(p: np.ndarray, y: np.ndarray, thr: np.ndarray, labels: list[str], case_ids: list[str],
                p_val: np.ndarray | None = None, target_deferral: float = 0.2, n_cases: int = 500,
                delta: float | None = None, seed: int = 1, n_traces: int = 5,
                sweep_targets: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)) -> dict:
    """Run the agent team on n_cases sampled test cases and summarise QA accept / defer.

    p: (N, L) test probabilities, y: (N, L) 0/1 labels, thr: (L,) thresholds from the validation split,
    p_val: (M, L) validation probabilities used to choose delta for `target_deferral` (and the sweep).
    If p_val is None, `delta` must be given.
    Returns {"decisions": DataFrame, "traces": list, "summary": dict, "sweep": DataFrame}.
    """
    if delta is None:
        if p_val is None:
            raise ValueError("give p_val (to choose delta on validation) or delta")
        delta = delta_for_target(p_val, thr, target_deferral)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(p), min(n_cases, len(p)), replace=False)
    q = recentre(p, thr)
    band = (1 / (1 + math.exp(delta)), 1 / (1 + math.exp(-delta)))
    team = build_default_team(predict_fn=lambda probs: probs, offline=True, abstain_band=band)
    rows, traces = [], []
    for t in pick:
        probs = {lab: float(q[t, j]) for j, lab in enumerate(labels)}
        probs["No Finding"] = float(1 - max(probs[l] for l in labels))
        bb = team.run(Case(case_id=str(case_ids[t]), image=probs))
        qa = bb.latest("qa_decision").content
        pred = q[t] >= 0.5
        truth = y[t] == 1
        rows.append({"case": int(t), "case_id": str(case_ids[t]), "decision": qa["decision"],
                     "n_issues": len(qa["issues"]), "issues": " | ".join(qa["issues"]),
                     "n_uncertain_findings": int((np.abs(_logit(p[t]) - _logit(thr)) < delta).sum()),
                     "label_accuracy": float((pred == truth).mean()),
                     "n_label_errors": int((pred != truth).sum()),
                     "all_labels_correct": bool((pred == truth).all())})
        if len(traces) < n_traces:
            traces.append(json.loads(bb.to_json()))
    dd = pd.DataFrame(rows)
    acc, dfr = dd[dd.decision == "accept_as_draft"], dd[dd.decision != "accept_as_draft"]
    summ = {"n_cases": int(len(dd)), "delta": float(delta), "odds_factor": float(math.exp(delta)),
            "target_validation_deferral": target_deferral if p_val is not None else None,
            "abstain_band": [round(b, 4) for b in band],
            "deferred_fraction": float(len(dfr) / max(len(dd), 1)),
            "accepted_mean_label_accuracy": float(acc.label_accuracy.mean()) if len(acc) else None,
            "deferred_mean_label_accuracy": float(dfr.label_accuracy.mean()) if len(dfr) else None,
            "accepted_all_correct": float(acc.all_labels_correct.mean()) if len(acc) else None,
            "deferred_all_correct": float(dfr.all_labels_correct.mean()) if len(dfr) else None,
            "accepted_mean_errors": float(acc.n_label_errors.mean()) if len(acc) else None,
            "deferred_mean_errors": float(dfr.n_label_errors.mean()) if len(dfr) else None}
    # sensitivity sweep on the same cases: delta chosen on validation for each target deferral fraction
    zs = np.abs(_logit(p[pick]) - _logit(thr))
    correct = (q[pick] >= 0.5) == (y[pick] == 1)
    sw = []
    pairs = [(t, delta_for_target(p_val, thr, t)) for t in sweep_targets] if p_val is not None else []
    pairs.append((None, math.log(2)))  # fixed odds-factor-2 rule, for reference
    for t, d in pairs:
        defer = (zs < d).any(1)
        sw.append({"target_validation_deferral": t, "delta": round(float(d), 4), "odds_factor": round(math.exp(d), 3),
                   "test_deferred_fraction": float(defer.mean()),
                   "accepted_mean_label_accuracy": float(correct[~defer].mean()) if (~defer).any() else np.nan,
                   "deferred_mean_label_accuracy": float(correct[defer].mean()) if defer.any() else np.nan,
                   "accepted_all_correct": float(correct[~defer].all(1).mean()) if (~defer).any() else np.nan,
                   "deferred_all_correct": float(correct[defer].all(1).mean()) if defer.any() else np.nan})
    return {"decisions": dd, "traces": traces, "summary": summ, "sweep": pd.DataFrame(sw)}
