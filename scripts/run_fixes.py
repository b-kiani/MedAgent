"""Notebook 07: corrections to notebooks 05 and 06.

1. Selective risk control (QA deferral) under two calibration designs (T20_conformal_designs, T20b, F12b).
   Notebook 05 calibrated on NIH validation patients and evaluated on the official test list. Those sets are not
   exchangeable, and the guarantee failed (violation rates 0.42-1.0 for delta = 0.1). Here the same procedure is also
   run on patient-wise halves of the test list, where calibration and evaluation cases are exchangeable, and a
   diagnostic table compares validation and test (risk, prevalence, margins).
2. Linear probes of the frozen foundation models refitted with full-batch L-BFGS (T22, T22a, F13 in fm/).
   Notebook 06 used minibatch AdamW with a fixed 4 steps per epoch for every training fraction below ~8,000 images,
   which under-trained the 1% and 10% probes. TorchXRayVision encoders now run in fp32.

Research code; not for clinical use.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_finalize as fin  # noqa: E402
import run_fm_benchmark as fmb  # noqa: E402
from medagent_fm.data import data_pipeline as dp  # noqa: E402
from medagent_fm.data.relocate import relocate_manifest_images  # noqa: E402
from medagent_fm.eval.analysis import style  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min] [fixes]", *a, flush=True)


def nih_manifest(a, out: Path) -> pd.DataFrame:
    """The NIH manifest exactly as prepare_data builds it (rows match the preds.npz row indices), without caching."""
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    for f in (Path(a.src) / "manifests").glob("*_manifest.*"):
        if not (out / "manifests" / f.name).exists():
            shutil.copy2(f, out / "manifests" / f.name)
        relocate_manifest_images(out / "manifests" / f.name, dp.default_roots(a.data_root), log=log)
    import run_open_experiments as roe

    nih = roe.read_table(next((out / "manifests").glob("nih_manifest.*")))
    return nih[nih["image_path"].notna()].reset_index(drop=True)


def figure_conformal(t: pd.DataFrame, out: Path):
    import matplotlib.pyplot as plt

    style()
    models = list(dict.fromkeys(t.model))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), squeeze=False)
    cols = {"within_test": "#1f77b4", "val_to_test": "#d62728"}
    names = {"within_test": "calibrated on test halves (exchangeable)", "val_to_test": "calibrated on validation (shifted)"}
    mk = {m: k for m, k in zip(models, ("o", "s", "^"))}
    for dz in ("within_test", "val_to_test"):
        for m in models:
            d = t[(t.design == dz) & (t.model == m)].sort_values("alpha_offset_from_test_risk")
            axes[0, 0].plot(d.alpha_offset_from_test_risk, d.violation_rate, marker=mk[m], color=cols[dz], lw=1,
                            label=f"{names[dz]}, {m}")
            axes[0, 1].plot(d.alpha_offset_from_test_risk, d.eval_coverage_mean, marker=mk[m], color=cols[dz], lw=1)
    delta = float(t.delta.iloc[0])
    axes[0, 0].axhline(delta, color="0.4", ls="--", lw=0.8)
    axes[0, 0].text(axes[0, 0].get_xlim()[1], delta, f" nominal {delta:g}", va="bottom", ha="right", fontsize=7, color="0.3")
    axes[0, 0].set_xlabel("target risk below full-coverage test risk")
    axes[0, 0].set_ylabel("share of splits with risk > target")
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[0, 1].set_xlabel("target risk below full-coverage test risk")
    axes[0, 1].set_ylabel("coverage of accepted cases")
    axes[0, 1].set_ylim(-0.03, 1.03)
    for ax, letter in zip(axes[0], "ab"):
        ax.text(-0.2, 1.08, letter, transform=ax.transAxes, fontweight="bold", va="bottom")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.savefig(out / "figures" / "F12b_conformal_designs.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="nb01 results")
    ap.add_argument("--tuned", required=True, help="nb04 results")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="/kaggle/working/results")
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2026])
    ap.add_argument("--alpha-offsets", nargs="+", type=float, default=[0.0, 0.005, 0.01, 0.02, 0.03, 0.05])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--fm-args", default="", help="extra arguments for run_fm_benchmark (smoke tests)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    for d in ("tables", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    summary = {"errors": {}}
    try:
        nih = nih_manifest(a, out)
        t, dg = fin.conformal_v2(a, nih, out)
        figure_conformal(t, out)
        summary["T20_conformal_designs"] = t.round(4).to_dict("records")
        summary["T20b_val_test_shift"] = dg.round(4).to_dict("records")
        log("conformal designs done")
    except Exception as e:
        traceback.print_exc()
        summary["errors"]["conformal"] = repr(e)
    if not a.skip_probes:
        try:
            fm_out = out / "fm"
            args = ["--src", a.src, "--tuned", a.tuned, "--out", str(fm_out), "--skip-vlm", "--probe-solver", "lbfgs"]
            if a.data_root:
                args += ["--data-root", a.data_root]
            args += a.fm_args.split()
            fmb.main(args)
            s = json.loads((fm_out / "summary_fm_benchmark.json").read_text())
            summary["fm"] = {k: s.get(k) for k in ("errors", "T22", "T23", "T24", "wall_clock_hours")}
            log("probes done")
        except Exception as e:
            traceback.print_exc()
            summary["errors"]["probes"] = repr(e)
    summary["wall_clock_hours"] = (time.time() - T0) / 3600
    (out / "summary_fixes.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("done")


if __name__ == "__main__":
    main()
