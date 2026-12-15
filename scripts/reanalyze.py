#!/usr/bin/env python
"""Re-run the analysis stages on a finished run's saved predictions (CPU only, no retraining).

    python scripts/reanalyze.py --src /kaggle/input/<run-output>/results --out /kaggle/working/results

Reads  <src>/runs/<encoder>_s<seed>/{preds.npz,metrics.json} and <src>/manifests/nih_manifest.* (read-only).
Writes <out>/tables, <out>/figures, <out>/summary.json, <out>/experiments_dashboard.md,
       <out>/reanalysis_notes.md.
Re-computed: stage 3 (all tables/figures, with signed subgroup differences) and the agent QA evaluation
(threshold-relative logit re-centring). Carried over unchanged from <src>: Grad-CAM pointing game (T9, T9b),
occlusion faithfulness (T10) and F6, which need the trained weights and images and were not affected.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medagent_fm.agents.evaluate import compare_deferral_rules, qa_evaluate  # noqa: E402
from medagent_fm.eval.analysis import NIH_LABELS, analyze, sigmoid, write_dashboard  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def read_table(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="results folder of the finished run (read-only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-agent-cases", type=int, default=500)
    ap.add_argument("--min-group", type=int, default=200, help="smallest subgroup (images) analysed")
    ap.add_argument("--fair-min-pos", type=int, default=10,
                    help="a label enters a subgroup macro-AUROC only with >= this many positive and negative images in every group")
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    hit = sorted((src / "manifests").glob("nih_manifest.*"))
    if not hit:
        raise SystemExit(f"no nih manifest under {src / 'manifests'}")
    nih = read_table(hit[0])
    nih = nih[nih["image_path"].notna()].reset_index(drop=True)  # same filter as the training run
    test_idx = np.where(nih["split"].to_numpy() == "test")[0]
    run_dirs = sorted(d for d in (src / "runs").glob("*_s*") if (d / "preds.npz").exists())
    log(f"{len(run_dirs)} runs with predictions under {src / 'runs'}")
    ref = np.load(run_dirs[0] / "preds.npz")
    if not np.array_equal(ref["test_rows"], test_idx):
        raise SystemExit("manifest order does not match the saved test_rows; refusing to analyse misaligned data")
    test_meta = nih.iloc[test_idx].reset_index(drop=True)

    log("stage 3: analysis (signed subgroup differences)")
    summary = analyze(out, test_meta, n_boot=a.n_boot, runs_dir=src / "runs", min_group=a.min_group,
                      fair_min_pos=a.fair_min_pos)
    write_dashboard(out, out / "experiments_dashboard.md", runs_dir=src / "runs")

    old = json.loads((src / "summary.json").read_text()) if (src / "summary.json").exists() else {}
    xa = dict(old.get("explainability_and_agents", {}))
    for f in ("T9_pointing_game.csv", "T9b_pointing_game_by_label.csv", "T10_occlusion.csv"):
        if (src / "tables" / f).exists():
            shutil.copy2(src / "tables" / f, out / "tables" / f)
    if (src / "figures" / "F6_gradcam_examples.png").exists():
        shutil.copy2(src / "figures" / "F6_gradcam_examples.png", out / "figures" / "F6_gradcam_examples.png")

    log("agents: QA deferral with threshold-relative logit re-centring")
    best = summary["best_encoder"]
    best_runs = [np.load(d / "preds.npz") for d in run_dirs if d.name.startswith(best + "_s")]
    p_ens = np.mean([sigmoid(r["test_logits"].astype(np.float32)) for r in best_runs], 0)
    y_test = best_runs[0]["test_y"]
    p_val = np.mean([sigmoid(r["val_logits"].astype(np.float32)) for r in best_runs], 0)
    thr = summary.get("thresholds_youden_val_full") or summary["thresholds_youden_val"]
    case_ids = nih.loc[test_idx, "image_id"].astype(str).tolist()
    qa = qa_evaluate(p_ens, y_test, np.array([thr[l] for l in NIH_LABELS]), list(NIH_LABELS), case_ids,
                     p_val=p_val, target_deferral=0.2, n_cases=a.n_agent_cases)
    qa["decisions"].to_csv(out / "tables" / "T11_agent_qa_decisions.csv", index=False)
    qa["sweep"].to_csv(out / "tables" / "T11b_agent_qa_delta_sweep.csv", index=False)
    (out / "agent_traces_example.json").write_text(json.dumps(qa["traces"], indent=1, default=str))
    xa["agents"] = qa["summary"]

    log("agents: case-level deferral rules at 20% validation deferral (full test split)")
    thr_v = np.clip(np.array([thr[l] for l in NIH_LABELS], dtype=np.float64), 1e-6, 1 - 1e-6)
    zl_t = np.stack([r["test_logits"].astype(np.float64) for r in best_runs])
    zl_v = np.stack([r["val_logits"].astype(np.float64) for r in best_runs])
    sd_t = {"prob": sigmoid(zl_t).std(0), "logit": zl_t.std(0)}
    sd_v = {"prob": sigmoid(zl_v).std(0), "logit": zl_v.std(0)}
    zt = np.log(thr_v / (1 - thr_v))

    def margin(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.abs(np.log(p / (1 - p)) - zt)

    scores_t = {"margin to threshold (QA rule)": -margin(p_ens).min(1),
                "seed disagreement, max SD (probability)": sd_t["prob"].max(1),
                "seed disagreement, max SD (logit)": sd_t["logit"].max(1),
                "margin / disagreement": -(margin(p_ens) / (1 + 10 * sd_t["prob"])).min(1)}
    scores_v = {"margin to threshold (QA rule)": -margin(p_val).min(1),
                "seed disagreement, max SD (probability)": sd_v["prob"].max(1),
                "seed disagreement, max SD (logit)": sd_v["logit"].max(1),
                "margin / disagreement": -(margin(p_val) / (1 + 10 * sd_v["prob"])).min(1)}
    correct = (p_ens >= thr_v) == (y_test == 1)
    rules = compare_deferral_rules(correct, scores_t, scores_v, nih.loc[test_idx, "patient_id"].to_numpy(),
                                   target=0.2, n_boot=a.n_boot)
    rules.to_csv(out / "tables" / "T11c_deferral_rules.csv", index=False)
    xa["deferral_rules"] = rules.round(4).to_dict("records")
    xa["agents_v1_superseded"] = old.get("explainability_and_agents", {}).get("agents")
    summary["explainability_and_agents"] = xa
    summary["run_status"] = old.get("run_status")
    summary["training_wall_clock_hours"] = old.get("wall_clock_hours")
    summary["reanalysis"] = {"source": str(src), "minutes": round((time.time() - T0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    (out / "reanalysis_notes.md").write_text(
        "# Re-analysis notes\n\n"
        "Same 18 trained runs and saved predictions as the source run; no model was retrained.\n\n"
        "1. **Subgroup analysis (T7, F5).** The first analysis reported the range (max - min) of subgroup "
        "macro-AUROC with a bootstrap interval. The range cannot be negative, so its interval could never "
        "contain zero. It is replaced by signed differences against a reference group (sex: M - F; age: "
        "<40 and 40-59 minus >=60) with patient-level percentile bootstrap 95% CIs. The macro average uses a "
        "fixed label set per attribute (labels with at least --fair-min-pos positive and negative images in "
        "every group; listed in summary.json 'fairness_label_sets'), and bootstrap replicates in which one of "
        "those labels lacks a class are discarded (n_boot_ok). Re-analysis run 1 let the label set change "
        "between replicates, which gave one-sided intervals for the <40 band; superseded. Ages outside 0-100 "
        "are treated as unknown. T7b gives every label's AUROC and positive count per group.\n"
        "2. **Agent QA deferral (T11, T11b).** The first analysis re-centred probabilities linearly "
        "(0.5 + p - threshold); with thresholds and probabilities mostly below 0.15 every finding fell "
        "inside the abstain band and all 500 cases were deferred. Probabilities are now re-centred in logit "
        "space so each threshold maps to 0.5. A case is deferred when any finding's odds are within a factor "
        "exp(delta) of its threshold odds, with delta chosen on the validation split so that 20% of validation "
        "cases are deferred (pre-specified), then applied unchanged to the test cases. T11b sweeps 5-50% "
        "and also shows a fixed factor-of-2 rule for reference. T11c compares case-level deferral rules "
        "(margin to threshold, seed disagreement, their ratio) on the full test split at the same 20% "
        "validation deferral, as the gain in accuracy of accepted cases over random deferral, with "
        "patient-level bootstrap CIs.\n"
        "3. **Selective prediction (T8, F4).** Seed disagreement is now also measured on the logit scale "
        "(SD of the seeds' logits). The SD of probabilities is small whenever a probability is near 0, so "
        "it partly re-encodes 'confident negative' rather than disagreement; both are reported. F4 legend "
        "moved below the axes and the first 1% of coverage (too few decisions) is not drawn.\n"
        "4. Unrounded validation thresholds are used for the QA evaluation (summary.json rounds to 4 "
        "decimals for display only).\n\n"
        "Unchanged and carried over: encoder metrics, DeLong tests, external IU results, calibration, "
        "Grad-CAM pointing game (T9, T9b), occlusion (T10), F6.\n")
    log("done")


if __name__ == "__main__":
    main()
