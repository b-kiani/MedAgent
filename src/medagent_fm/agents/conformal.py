"""Deferral with a finite-sample guarantee for the QA agent (selective risk control).

The QA agent accepts a case when its confidence score s(x) >= lambda and defers it otherwise. For a target
risk alpha and error level delta we pick lambda on a calibration set so that, with probability at least
1 - delta over the calibration draw, the risk of ACCEPTED cases is at most alpha:

    P( E[loss | s(X) >= lambda_hat] <= alpha ) >= 1 - delta.

For a fixed lambda the accepted calibration cases are i.i.d. draws from the accepted-case distribution, so
the Hoeffding-Bentkus p-value (Bates et al. 2021; Angelopoulos et al. 2021, "Learn then Test") tests
H0: risk(lambda) > alpha. Testing a fixed grid of K candidates with Bonferroni (delta / K) and choosing the
valid candidate with the largest coverage controls the family-wise error, as in Geifman & El-Yaniv's SGR.
Loss per case: mean per-finding error (in [0, 1]).

Exchangeability between calibration and test cases is assumed; under distribution shift (e.g. another
hospital) the guarantee does not transfer, which is why the external IU set is reported separately.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def hb_pvalue(risk_hat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for H0: mean loss > alpha, from n i.i.d. losses in [0, 1] with mean risk_hat."""
    if n <= 0:
        return 1.0
    a = min(risk_hat, alpha)

    def h1(x, y):
        x = min(max(x, 1e-12), 1 - 1e-12)
        return x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y))

    hoeff = float(np.exp(-n * h1(a, alpha))) if risk_hat < alpha else 1.0
    bentkus = float(np.e * binom.cdf(np.ceil(n * risk_hat), n, alpha))
    return float(min(1.0, hoeff, bentkus))


def calibrate_selective(score: np.ndarray, loss: np.ndarray, alpha: float, delta: float = 0.1,
                        coverages: np.ndarray | None = None) -> dict:
    """Largest-coverage threshold whose accepted-case risk is certified <= alpha (Bonferroni over the grid)."""
    score, loss = np.asarray(score, float), np.asarray(loss, float)
    coverages = np.linspace(0.05, 1.0, 20) if coverages is None else np.asarray(coverages)
    lams = np.quantile(score, 1 - coverages)  # accept the top `coverage` share of calibration cases
    k = len(lams)
    best = None
    rows = []
    for c, lam in zip(coverages, lams):
        acc = score >= lam
        n = int(acc.sum())
        r = float(loss[acc].mean()) if n else 1.0
        p = hb_pvalue(r, n, alpha)
        ok = p <= delta / k
        rows.append({"target_coverage": float(c), "lambda": float(lam), "n_accepted": n, "risk_hat": r, "p_value": p, "certified": ok})
        if ok and (best is None or c > best["target_coverage"]):
            best = rows[-1]
    return {"lambda": best["lambda"] if best else np.inf, "certified_coverage_cal": best["target_coverage"] if best else 0.0,
            "grid": rows}


def evaluate_selective(score: np.ndarray, loss: np.ndarray, lam: float) -> dict:
    acc = np.asarray(score) >= lam
    return {"coverage": float(acc.mean()), "risk_accepted": float(np.asarray(loss)[acc].mean()) if acc.any() else np.nan,
            "risk_full": float(np.mean(loss)), "n_accepted": int(acc.sum())}
