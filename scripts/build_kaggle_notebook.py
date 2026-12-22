"""Build notebooks/00_medagent_fm_kaggle_setup.ipynb: a self-contained Kaggle notebook that writes
the medagent_fm package into /kaggle/working, verifies the attached inputs, runs the data
pipeline on each attached dataset, runs the smoke tests, and (on GPU) a short baseline run.

    python scripts/build_kaggle_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
import sys

WHICH = sys.argv[1] if len(sys.argv) > 1 else "00"
FILES = sorted(p for p in (ROOT / "src").rglob("*.py") if "__pycache__" not in str(p)) + [
    ROOT / "scripts" / "train_image_baseline.py", ROOT / "scripts" / "run_open_experiments.py",
    ROOT / "scripts" / "reanalyze.py", ROOT / "scripts" / "run_stage_bd.py", ROOT / "scripts" / "run_hpo.py",
    ROOT / "scripts" / "run_finalize.py", ROOT / "scripts" / "run_fm_benchmark.py", ROOT / "scripts" / "run_fixes.py", ROOT / "scripts" / "run_extras.py",
    ROOT / "scripts" / "run_external_vindr.py", ROOT / "scripts" / "run_final_fixes.py", ROOT / "scripts" / "run_revision.py", ROOT / "scripts" / "run_revision2.py",
    ROOT / "tests" / "test_smoke.py", ROOT / "configs" / "datasets.yaml", ROOT / "configs" / "experiments_phase1.yaml",
]

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
    md("# MedAgent-FM · 00 Kaggle setup\n\n"
       "Self-contained setup notebook: writes the `medagent_fm` package, checks attached datasets, "
       "builds unified manifests + QA/anonymization reports, runs CPU smoke tests and (with a GPU "
       "accelerator) a short image baseline.\n\n"
       "**Data rules.** Only open/properly licensed datasets are attached here. MIMIC-CXR, MIMIC-IV "
       "(full), CheXpert and UK Biobank must stay on your own or institutional compute (their "
       "agreements forbid sharing or online platforms). Competition datasets (RSNA, VinBigData, SIIM) "
       "appear only after you join each competition and accept its rules yourself.\n\n"
       "Research code; not for clinical use."),
    code("import os, sys, json, subprocess, pathlib\n"
         "print(sys.version)\n"
         "!nvidia-smi || echo 'no GPU accelerator attached'\n"
         "print('inputs:', sorted(os.listdir('/kaggle/input')) if os.path.exists('/kaggle/input') else 'none')"),
    md("## 1 · Write the package"),
]
for f in FILES:
    rel = f.relative_to(ROOT)
    target = Path("/kaggle/working/medagent-fm") / rel
    cells.append(code(
        f"import pathlib; pathlib.Path('{target.parent}').mkdir(parents=True, exist_ok=True)\n"
        f"pathlib.Path('{target}').write_text({f.read_text()!r})\nprint('wrote {rel}')"))
cells += [
    code("%cd /kaggle/working/medagent-fm\n"
         "sys.path.insert(0, '/kaggle/working/medagent-fm/src')\n"
         "!pip -q install pytest 2>/dev/null; python -m pytest tests -q"),
    md("## 2 · Locate attached datasets"),
    code("from medagent_fm.data.data_pipeline import find_file\n"
         "probe = {\n"
         "  'nih': ['Data_Entry_2017*.csv'],\n"
         "  'iu': ['indiana_reports.csv'],\n"
         "  'mimic_demo': ['admissions.csv.gz', 'admissions.csv'],\n"
         "}\n"
         "found = {k: str(find_file(['/kaggle/input'], v)) for k, v in probe.items()}\n"
         "print(json.dumps(found, indent=2))"),
    md("## 3 · Unified manifests, QA and anonymization checks\n"
       "Image QA runs on a 2,000-image sample per dataset (set `--qa-sample -1` for all images)."),
    code("for ds, hit in found.items():\n"
         "    if hit == 'None':\n"
         "        print('skip', ds, '(not attached)'); continue\n"
         "    r = subprocess.run([sys.executable, '-m', 'medagent_fm.data.data_pipeline', '--dataset', ds,\n"
         "                        '--out', '/kaggle/working/manifests', '--qa-sample', '2000'],\n"
         "                       cwd='src', capture_output=True, text=True)\n"
         "    print(r.stdout[-2500:], r.stderr[-1500:])"),
    code("import pandas as pd, glob\n"
         "for f in sorted(glob.glob('/kaggle/working/manifests/*_report.json')):\n"
         "    rep = json.load(open(f)); a = rep['alignment']\n"
         "    print(rep['dataset'], '| rows', a['rows'], '| patients', a['patients'], '| leakage', a['patients_in_multiple_splits'], '| splits', a['split_counts'])\n"
         "    print('  QA:', rep['image_qa']); print('  PHI scan:', rep['phi_scan'])"),
    md("## 4 · Short GPU baseline (optional)\n"
       "Runs only when a GPU is attached (Settings → Accelerator → GPU T4 x2). Subsampled smoke run; "
       "full Stage-A runs are listed in `configs/experiments_phase1.yaml`."),
    code("import torch\n"
         "nih = glob.glob('/kaggle/working/manifests/nih_manifest.*')\n"
         "if torch.cuda.is_available() and nih:\n"
         "    !python scripts/train_image_baseline.py --manifest {nih[0]} --encoder densenet121 --epochs 2 \\\n"
         "        --batch-size 64 --max-train 8000 --seed 42 --out /kaggle/working/experiments\n"
         "else:\n"
         "    print('No GPU or no NIH manifest: skipping baseline run')"),
    code("!ls -R /kaggle/working/experiments 2>/dev/null | head -40"),
]
if WHICH == "01":
    head = [
        md("# MedAgent-FM · 01 open-data experiments\n\n"
           "One unattended GPU session (T4 x2, Internet on) that runs the whole open-data suite:\n"
           "manifests → 224-px image cache → Stage A (6 encoders × 3 seeds on NIH ChestX-ray14, official split; one training process per GPU, seed-major job queue, ≤5 epochs with early stopping) → "
           "analysis (bootstrap CIs, DeLong + Holm, external test on IU X-ray, calibration, subgroup AUROC, "
           "selective prediction) → Grad-CAM pointing game, occlusion faithfulness and 8-agent QA traces.\n\n"
           "A time budget (checked before every run and after every epoch) stops training at 9.5 h so analysis always finishes inside Kaggle's 12-h limit; runs that do not fit are recorded as skipped. "
           "EHR-fusion, prognosis and report-generation experiments need credentialed MIMIC data and do not run here.\n\n"
           "Research code; not for clinical use."),
        code("import os, sys, json, subprocess, pathlib\n!nvidia-smi\nprint(sorted(os.listdir('/kaggle/input')))"),
        md("## 1 · Write the package"),
    ]
    write_cells = [c for c in cells if c.cell_type == "code" and c.source.startswith("import pathlib; pathlib.Path(")]
    cells = head + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run every stage (streams progress; ~10–11 h)"),
        code("!python scripts/run_open_experiments.py --out /kaggle/working/results --cache-dir /tmp/medagent_cache "
             "--time-budget-h 9.5 --batch-size 96 --workers 2"),
        md("## 3 · Results"),
        code("import json, pandas as pd, glob\n"
             "s = json.load(open('/kaggle/working/results/summary.json'))\n"
             "print(json.dumps({k: v for k, v in s.items() if k not in ('fairness',)}, indent=1, default=str)[:6000])\n"
             "for f in sorted(glob.glob('/kaggle/working/results/tables/*.csv')):\n"
             "    print('\\n==', f.split('/')[-1])\n"
             "    try:\n        print(pd.read_csv(f).head(20).to_string())\n"
             "    except Exception as e:\n        print('(empty)', e)"),
        code("from IPython.display import Image, display\n"
             "for f in sorted(glob.glob('/kaggle/working/results/figures/*.png')):\n"
             "    print(f); display(Image(f, width=700))"),
    ]

if WHICH == "02":
    write_cells = [c for c in cells if c.cell_type == "code" and c.source.startswith("import pathlib; pathlib.Path(")]
    cells = [
        md("# MedAgent-FM · 02 re-analysis of the Stage A run\n\n"
           "CPU only (no accelerator, no GPU quota). Reads the saved predictions of notebook "
           "**MedAgent-FM 01 open experiments** (attach its output as an input) and re-runs the analysis with "
           "two corrections: signed subgroup differences over a fixed label set with patient-level bootstrap CIs "
           "(T7, T7b, F5), and the agent QA deferral with threshold-relative logit re-centring and a "
           "validation-chosen abstain band (T11, T11b), a comparison of deferral rules (T11c), and seed "
           "disagreement on the logit scale (T8, F4). Nothing is "
           "retrained. Grad-CAM pointing game, occlusion and F6 are carried over.\n\n"
           "Research code; not for clinical use."),
        code("import os, glob, json\n"
             "hits = [h for h in glob.glob('/kaggle/input/**/results/summary.json', recursive=True)\n"
             "        if os.path.isdir(os.path.join(os.path.dirname(h), 'runs'))]\n"
             "print(hits)\n"
             "assert len(hits) == 1, 'attach exactly one output of MedAgent-FM 01 open experiments'\n"
             "SRC = os.path.dirname(hits[0])\n"
             "print('source:', SRC, '| runs:', len(glob.glob(SRC + '/runs/*_s*/preds.npz')))"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Re-analyse (about 20-30 min on CPU)"),
        code("!python scripts/reanalyze.py --src {SRC} --out /kaggle/working/results --n-boot 1000 --n-agent-cases 500"),
        md("## 3 · Results"),
        code("import pandas as pd\n"
             "s = json.load(open('/kaggle/working/results/summary.json'))\n"
             "print(json.dumps(s['explainability_and_agents'], indent=1, default=str)[:4000])\n"
             "print(json.dumps(s.get('fairness_label_sets'), indent=1))\n"
             "for f in ['T7_subgroup_auroc.csv', 'T11b_agent_qa_delta_sweep.csv', 'T11c_deferral_rules.csv', 'T8_selective_prediction.csv', 'T1_encoder_comparison_nih_test.csv']:\n"
             "    print('\\n==', f); print(pd.read_csv('/kaggle/working/results/tables/' + f).round(4).to_string())\n"
             "t7b = pd.read_csv('/kaggle/working/results/tables/T7b_subgroup_auroc_by_label.csv')\n"
             "w = t7b[t7b.attribute == 'age'].pivot_table(index=['encoder', 'label'], columns='group', values='auroc')\n"
             "w['<40 minus >=60'] = w['<40'] - w['>=60']\n"
             "npos = t7b[(t7b.attribute == 'age') & (t7b.encoder == t7b.encoder.iloc[0])].pivot_table(index='label', columns='group', values='n_pos')\n"
             "print('\\n== positives per age band'); print(npos.to_string())\n"
             "print('\\n== per-label AUROC by age band'); print(w.round(4).to_string())"),
        code("from IPython.display import Image, display\n"
             "for f in ['F4_risk_coverage.png', 'F5_subgroup_auroc.png']:\n"
             "    print(f); display(Image('/kaggle/working/results/figures/' + f, width=700))"),
    ]

FIND_SRC = ("import os, glob, json\n"
            "hits = [h for h in glob.glob('/kaggle/input/**/results/summary.json', recursive=True)\n"
            "        if os.path.isdir(os.path.join(os.path.dirname(h), 'runs'))]\n"
            "print(hits)\n"
            "assert len(hits) == 1, 'attach exactly one output of MedAgent-FM 01 open experiments'\n"
            "SRC = os.path.dirname(hits[0])\n"
            "print('source:', SRC, '| weights:', len(glob.glob(SRC + '/runs/*_s*/best_state.pt')))\n"
            "!nvidia-smi --query-gpu=name,memory.total --format=csv || echo 'no GPU'\n"
            "!df -h /tmp /kaggle/working | tail -2")

if WHICH in ("03", "04", "05", "06", "07", "07b", "08", "09", "09b", "10", "11", "12"):
    write_cells = [c for c in cells if c.cell_type == "code" and c.source.startswith("import pathlib; pathlib.Path(")]
    show_figs = lambda names: code("from IPython.display import Image, display\n"
                                   f"for f in {names!r}:\n"
                                   "    p = '/kaggle/working/results/figures/' + f\n"
                                   "    print(f); display(Image(p, width=760)) if os.path.exists(p) else print('(missing)')")
    show_tabs = lambda names: code("import pandas as pd\npd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)\n"
                                   f"for f in {names!r}:\n"
                                   "    p = '/kaggle/working/results/tables/' + f\n"
                                   "    print('\\n==', f); print(pd.read_csv(p).round(4).to_string() if os.path.exists(p) else '(missing)')")
if WHICH == "03":
    cells = [
        md("# MedAgent-FM · 03 saliency benchmark, open-data fusion and component ablations\n\n"
           "GPU T4 x2. Inputs: the output of **MedAgent-FM 01 open experiments** (trained weights, predictions, "
           "manifests), optionally the output of **MedAgent-FM 02 re-analysis** (for the ablation table), and the NIH "
           "ChestX-ray14 and IU X-ray datasets. No image encoder is retrained.\n\n"
           "1. Grad-CAM pointing game on NIH expert boxes + occlusion faithfulness, for all six encoders (T13, F8).\n"
           "2. Fusion of frozen convnext-tiny image features with NIH metadata (age, sex, view position, follow-up "
           "number): image only, metadata only, 4 fusion blocks x 3 modality-dropout rates, leave-one-variable-out; "
           "3 seeds; test scored with and without metadata (T12, F7).\n"
           "3. Component ablation table (T15).\n\n"
           "Research code; not for clinical use."),
        code(FIND_SRC + "\n"
             "rean = [os.path.dirname(h) for h in glob.glob('/kaggle/input/**/results/reanalysis_notes.md', recursive=True)]\n"
             "REAN_ARG = f'--reanalysis {rean[0]}' if rean else ''\n"
             "print('re-analysis:', rean)"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 1-1.5 h: image cache ~25 min, saliency ~15 min, fusion ~30 min)"),
        code("!python scripts/run_stage_bd.py --src {SRC} {REAN_ARG} --out /kaggle/working/results"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_stage_bd.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'saliency_error', 'fusion_error')}, indent=1))\n"
             "f = s.get('fusion', {})\n"
             "print(json.dumps({k: f.get(k) for k in ('metadata', 'alignment', 'best_config_by_val', 'frozen_head_vs_stage_a_end_to_end')}, indent=1, default=str))"),
        show_tabs(["T13_saliency_by_encoder.csv", "T12_fusion_summary.csv", "T12b_fusion_best_per_label.csv", "T15_component_ablation.csv"]),
        show_figs(["F8_saliency_by_encoder.png", "F7_fusion_vs_image_only.png"]),
    ]
if WHICH == "04":
    cells = [
        md("# MedAgent-FM · 04 hyperparameter search and retrain (Stage C)\n\n"
           "GPU T4 x2, internet on (pretrained weights). Inputs: the output of **MedAgent-FM 01 open experiments** "
           "and the NIH ChestX-ray14 and IU X-ray datasets.\n\n"
           "1. Optuna TPE + median pruning, 30 trials of convnext-tiny on a fixed 20,000-image training subset "
           "(4 epochs each, validation macro-AUROC). Search space: learning rate, weight decay, batch size, image size "
           "(224/320), loss (BCE / class-weighted BCE). Trial 0 is the Stage-A setting.\n"
           "2. Retrain of the best setting on the full training split, 3 seeds.\n"
           "3. Tuned vs Stage-A convnext-tiny on NIH test (paired patient bootstrap, DeLong + Holm) and IU external "
           "(T14a-d, F9).\n\n"
           "Research code; not for clinical use."),
        code(FIND_SRC + "\n"
             "try:\n    import optuna; print('optuna', optuna.__version__)\n"
             "except ImportError:\n    import subprocess, sys; subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'optuna'], check=True)\n"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 6-8 h: caches ~35 min, search <=5 h from start, retrain ~2-2.5 h)"),
        code("!python scripts/run_hpo.py --src {SRC} --out /kaggle/working/results"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_hpo.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'n_trials', 'stage_a_default_trial', 'best_trial', "
             "'param_importance', 'tuned_vs_stage_a', 'delong_significant_after_holm', 'analysis_error')}, indent=1, default=str))"),
        show_tabs(["T14c_tuned_vs_stage_a.csv", "T14b_param_importance.csv", "T14d_delong_tuned_vs_stage_a.csv"]),
        code("t = pd.read_csv('/kaggle/working/results/tables/T14a_hpo_trials.csv')\n"
             "print(t.drop(columns=[c for c in t.columns if 'history' in c]).sort_values('value', ascending=False).round(4).to_string())"),
        show_figs(["F9_hpo.png"]),
    ]

FIND_TUNED = ("tuned = [os.path.dirname(h) for h in glob.glob('/kaggle/input/**/results/summary_hpo.json', recursive=True)]\n"
              "print('tuned:', tuned)\n"
              "assert len(tuned) == 1, 'attach exactly one output of MedAgent-FM 04 HPO'\n"
              "TUNED = tuned[0]\n"
              "import torch\nGPU = torch.cuda.is_available()\nprint('GPU:', GPU, torch.cuda.device_count())")
if WHICH == "05":
    cells = [
        md("# MedAgent-FM · 05 finalise the open-data experiments\n\n"
           "GPU T4 x2, internet on. Inputs: outputs of **MedAgent-FM 01 open experiments** and **MedAgent-FM 04 HPO**, "
           "the NIH ChestX-ray14 and IU X-ray datasets.\n\n"
           "1. Resolution ablation: the tuned hyperparameters retrained at 224 px, 3 seeds (T16).\n"
           "2. Saliency methods: Grad-CAM, Grad-CAM++, Integrated Gradients and attention rollout (ViTs) on ConvNeXt-T, "
           "DenseNet-121, ViT-B, DINOv2 and the tuned ConvNeXt-T; pointing game + occlusion (T17, F10).\n"
           "3. Fusion capacity control: cross-attention head with all metadata masked (T18).\n"
           "4. Robustness to acquisition shift and QA deferral under shift: 7 corruptions x 2 severities (T19, F11).\n"
           "5. Headline re-analysis with the tuned model (fairness by sex, age and view; calibration; deferral).\n"
           "6. QA deferral with a finite-sample risk guarantee (T20, F12); deferral on the external IU set (T21).\n\n"
           "Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n"
             "SMOKE = '' if GPU else '--skip-train --max-boxes 20 --n-occlusion 16 --robust-n 200 --n-splits 10 --n-boot 50 --skip-headline'\n"
             "print('smoke args:', SMOKE or '(none: full run)')"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 3.5-4.5 h: cache ~25 min; retraining ~2.5-3 h on one GPU while the other runs the rest)"),
        code("!python scripts/run_finalize.py --src {SRC} --tuned {TUNED} --out /kaggle/working/results {SMOKE}"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_finalize.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'tuned_params', 'errors', 'job_errors', 'worker_exit_codes')}, indent=1, default=str)[:6000])\n"
             "print(json.dumps(s.get('headline'), indent=1, default=str)[:3000])"),
        show_tabs(["T16_resolution_ablation.csv", "T17_saliency_methods.csv", "T18_fusion_capacity_control.csv",
                   "T19_robustness_shift.csv", "T20_conformal_deferral.csv", "T21_iu_deferral.csv"]),
        code("import pandas as pd\nfor f in ['T1_encoder_comparison_nih_test.csv', 'T6_calibration_best_encoder.csv', 'T7_subgroup_auroc.csv', "
             "'T8_selective_prediction.csv', 'T11c_deferral_rules.csv']:\n"
             "    p = '/kaggle/working/results/headline/tables/' + f\n"
             "    print('\\n== headline', f); print(pd.read_csv(p).round(4).to_string() if os.path.exists(p) else '(missing)')"),
        show_figs(["F10_saliency_methods.png", "F11_robustness.png", "F12_conformal_deferral.png"]),
    ]
if WHICH == "06":
    cells = [
        md("# MedAgent-FM · 06 foundation-model comparison\n\n"
           "GPU T4 x2, **internet on** (downloads BiomedCLIP, RAD-DINO, CLIP, DINOv2, TorchXRayVision and Qwen2.5-VL-3B). "
           "Inputs: outputs of **MedAgent-FM 01 open experiments** and **MedAgent-FM 04 HPO**, the NIH ChestX-ray14 and "
           "IU X-ray datasets.\n\n"
           "1. Frozen-encoder linear probes of general, biomedical and chest-X-ray foundation models with 1%, 10% and "
           "100% of training labels; NIH test and IU external (T22, F13).\n"
           "2. Zero-shot CLIP and BiomedCLIP (T23).\n"
           "3. Evidence sensitivity: a general vision-language model and the fine-tuned classifier with the expert box "
           "masked vs the same box moved; VLM zero-shot on boxed findings (T24, T24b).\n\n"
           "RAD-DINO's pretraining images include NIH ChestX-ray14, so its NIH-test results may be optimistic.\n\n"
           "Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n"
             "import subprocess, sys, importlib\n"
             "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open_clip_torch', 'torchxrayvision'], check=True)\n"
             "import transformers\nfrom packaging.version import Version\n"
             "if Version(transformers.__version__) < Version('4.49'):\n"
             "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.49', 'accelerate'], check=True)\n"
             "print(subprocess.run([sys.executable, '-c', 'import transformers, open_clip, torchxrayvision, timm; "
             "print(transformers.__version__, open_clip.__version__, torchxrayvision.__version__, timm.__version__)'], "
             "capture_output=True, text=True).stdout)\n"
             "SMOKE = '' if GPU else '--max-images 1500 --vlm-max-boxes 3 --vlm-negatives 2 --n-draws 1 --fractions 0.1 1.0 --batch 32 --n-boot 50 --clf-seeds 13'\n"
             "print('smoke args:', SMOKE or '(none: full run)')"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 1-1.5 h on GPU: cache ~25 min, features ~20 min, VLM ~30 min on the second GPU)"),
        code("!python scripts/run_fm_benchmark.py --src {SRC} --tuned {TUNED} --out /kaggle/working/results {SMOKE}"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_fm_benchmark.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'errors', 'vlm_exit_code')}, indent=1, default=str)[:6000])"),
        show_tabs(["T22_foundation_model_probes.csv", "T22a_probe_runs.csv", "T23_zero_shot.csv", "T24_evidence_sensitivity.csv",
                   "T24b_vlm_zero_shot_boxed.csv"]),
        show_figs(["F13_foundation_models.png"]),
    ]

if WHICH in ("07", "07b"):
    cells = [
        md("# MedAgent-FM · 07 corrections to notebooks 05 and 06\n\n"
           "GPU T4 x2, **internet on**. Inputs: outputs of **MedAgent-FM 01 open experiments** and **MedAgent-FM 04 HPO**, "
           "the NIH ChestX-ray14 and IU X-ray datasets.\n\n"
           "1. QA deferral with a finite-sample guarantee under two calibration designs: patient-wise halves of the test "
           "list (exchangeable) and validation to test (shifted, as in notebook 05), plus a validation-vs-test shift "
           "table (T20_conformal_designs, T20b, F12b).\n"
           "2. Frozen foundation-model linear probes refitted with full-batch L-BFGS, TorchXRayVision in fp32 "
           "(fm/tables/T22, T22a, T23, T24; fm/figures/F13). The VLM is not rerun.\n\n"
           "Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n"
             "import subprocess, sys\n"
             "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open_clip_torch', 'torchxrayvision'], check=True)\n"
             "import transformers\nfrom packaging.version import Version\n"
             "if Version(transformers.__version__) < Version('4.49'):\n"
             "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.49', 'accelerate'], check=True)\n"
             "SMOKE = '' if GPU else '--n-splits 10 --fm-args \"--n-draws 1 --fractions 0.1 1.0 --batch 32 --n-boot 50 --clf-seeds 13\"'\n"
             "print('smoke args:', SMOKE or '(none: full run)')"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 1 h on GPU: conformal ~5 min on CPU, image cache ~25 min, features ~20 min, probes ~10 min)"),
        code("!python scripts/run_fixes.py --src {SRC} --tuned {TUNED} --out /kaggle/working/results "
             + ("--skip-probes" if WHICH == "07b" else "{SMOKE}")),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_fixes.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'errors')}, indent=1, default=str))\n"
             "import pandas as pd\npd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)\n"
             "for f in ['tables/T20_conformal_designs.csv', 'tables/T20b_val_test_shift.csv', 'fm/tables/T22_foundation_model_probes.csv', "
             "'fm/tables/T22a_probe_runs.csv']:\n"
             "    p = '/kaggle/working/results/' + f\n"
             "    print('\\n==', f); print(pd.read_csv(p).round(4).to_string() if os.path.exists(p) else '(missing)')"),
        code("from IPython.display import Image, display\n"
             "for f in ['figures/F12b_conformal_designs.png', 'fm/figures/F13_foundation_models.png']:\n"
             "    p = '/kaggle/working/results/' + f\n"
             "    print(f); display(Image(p, width=760)) if os.path.exists(p) else print('(missing)')"),
    ]

if WHICH == "08":
    FIND_MORE = ("fin = [os.path.dirname(h) for h in glob.glob('/kaggle/input/**/results/summary_finalize.json', recursive=True)]\n"
                 "print('nb05:', fin)\nassert len(fin) == 1, 'attach exactly one output of MedAgent-FM 05 finalize'\nFIN = fin[0]\n"
                 "prb = [os.path.join(os.path.dirname(h), 'fm', 'probes') for h in glob.glob('/kaggle/input/**/results/summary_fixes.json', recursive=True)\n"
                 "       if os.path.isdir(os.path.join(os.path.dirname(h), 'fm', 'probes'))]\n"
                 "print('nb07 probes:', prb)\nassert len(prb) == 1, 'attach exactly one output of MedAgent-FM 07 fixes'\nPROBES = prb[0]\n"
                 "print(len(glob.glob(PROBES + '/*.npz')), 'probe prediction files')")
    cells = [
        md("# MedAgent-FM · 08 deferral under shift, deferral scores, label efficiency\n\n"
           "GPU T4 x2. Inputs: outputs of **MedAgent-FM 01 open experiments**, **04 HPO**, **05 finalize** and **07 fixes**, "
           "the NIH ChestX-ray14 and IU X-ray datasets.\n\n"
           "1. How many labelled deployment patients restore the deferral guarantee (T27a).\n"
           "2. Label-shift reweighting of validation calibration without deployment labels, BBSE and oracle (T27b).\n"
           "3. Deferral scores compared: risk-coverage area and guaranteed coverage (T27c, F16).\n"
           "4. Fine-tuning ConvNeXt-T on the same 1% and 10% patient draws as the frozen probes (T26, F15).\n\n"
           "Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n" + FIND_MORE + "\n"
             "SMOKE = '' if GPU else '--skip-ft --n-splits 20 --n-boot 50'\nprint('smoke args:', SMOKE or '(none: full run)')"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 1.5 h on GPU: image cache ~25 min, 6 fine-tunes split over 2 GPUs ~45 min; deferral analyses on CPU meanwhile)"),
        code("!python scripts/run_extras.py --src {SRC} --tuned {TUNED} --finalized {FIN} --probes {PROBES} --out /kaggle/working/results {SMOKE}"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_extras.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'errors', 'worker_exit_codes', 'job_errors')}, indent=1, default=str))\n"
             "import pandas as pd\npd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)\n"
             "for f in ['T27a', 'T27b', 'T27b_priors', 'T27c', 'T26', 'T26a_label_efficiency_runs']:\n"
             "    p = f'/kaggle/working/results/tables/{f}.csv' if not f.startswith('T26a') else '/kaggle/working/results/tables/T26a_label_efficiency_runs.csv'\n"
             "    p = p if os.path.exists(p) else p.replace('.csv', '_label_efficiency.csv')\n"
             "    print('\\n==', f); print(pd.read_csv(p).round(4).to_string() if os.path.exists(p) else '(missing)')"),
        code("from IPython.display import Image, display\n"
             "for f in ['F15_label_efficiency.png', 'F16_deferral_scores.png']:\n"
             "    p = '/kaggle/working/results/figures/' + f\n"
             "    print(f); display(Image(p, width=760)) if os.path.exists(p) else print('(missing)')"),
    ]

if WHICH in ("09", "09b", "10", "11"):
    EXTRA09 = ("" if WHICH == "09" else
               " --fms biomedclip clip_vitb16 xrv_chex xrv_mimic imagenet_convnext_tiny --skip-xai --skip-t27c-rerun "
               "--sup-groups tuned320 stageA_convnext_tiny")
    FIND_FIN = ("fin = [os.path.dirname(h) for h in glob.glob('/kaggle/input/**/results/summary_finalize.json', recursive=True)]\n"
                "print('nb05:', fin)\nassert len(fin) == 1, 'attach exactly one output of MedAgent-FM 05 finalize'\nFIN = fin[0]\n"
                "vd = [os.path.dirname(f) for pat in ('/kaggle/input/*/train.csv', '/kaggle/input/*/*/train.csv', '/kaggle/input/*/*/*/train.csv')\n"
                "      for f in glob.glob(pat) if os.path.isdir(os.path.join(os.path.dirname(f), 'train')) and 'rad_id' in open(f).readline()]\n"
                "print('VinBigData:', vd)\nassert len(vd) == 1, 'add the competition vinbigdata-chest-xray-abnormalities-detection as an input'\n"
                "VD = vd[0]\nprint(len(glob.glob(VD + '/train/*.dicom')), 'training DICOMs')")
    cells = [
        md(("# MedAgent-FM · 09 external test on VinDr-CXR\n\n" if WHICH == "09" else
            "# MedAgent-FM · 09b VinDr: the frozen encoders notebook 09 missed\n\n"
            "Notebook 09 ran without open_clip and torchxrayvision installed, so its BiomedCLIP, CLIP and both "
            "TorchXRayVision probes failed. This run adds them, with the ImageNet probe, the tuned ConvNeXt-T and Stage A "
            "ConvNeXt-T again as references for the paired comparisons. Saliency and the notebook 08 rerun are skipped.\n\n") +
           "GPU T4 x2, internet on (frozen encoders are downloaded). Inputs: outputs of **MedAgent-FM 01 open experiments**, "
           "**04 HPO** and **05 finalize**, the NIH ChestX-ray14 and IU X-ray datasets, and the competition "
           "**VinBigData Chest X-ray Abnormalities Detection** (its rules accepted by the account owner).\n\n"
           "Nothing is trained or tuned on VinDr: thresholds, temperatures and deferral rules come from NIH validation. "
           "The 15,000 labelled competition images (3 radiologists each, with boxes) are the test set.\n\n"
           "1. External AUROC of every fine-tuned model and frozen-encoder probe on the 9 shared findings (T28a-c, F17).\n"
           "2. Radiologists vs model, each reader against the other two (T28d, F18); calibration and subgroups (T28e-f).\n"
           "3. Deferral guarantee carried from NIH to VinDr, and what restores it (T29a-e, F19).\n"
           "4. Pointing game on the readers' boxes vs NIH (T30, F20).\n\n"
           "Competition rules: non-commercial research use, no redistribution. Decoded images, per-image labels and "
           "predictions stay in /tmp; only aggregate tables and figures are saved. Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n" + FIND_FIN + "\n"
             "SMOKE = '' if GPU else '--skip-fm --max-vindr 300 --xai-per-label 5 --n-splits 10 --n-boot 50 --n-boot-readers 20 --n-boot-aurc 20'\n"
             "print('smoke args:', SMOKE or '(none: full run)')"),
        code("!pip install -q pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg open_clip_torch torchxrayvision 2>&1 | tail -2\n"
             "import pydicom, open_clip, torchxrayvision; print('pydicom', pydicom.__version__, '| open_clip', open_clip.__version__, "
             "'| torchxrayvision', torchxrayvision.__version__)"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 2-2.5 h on GPU: NIH probes on both GPUs while the CPU decodes the DICOMs, then VinDr inference, "
           "saliency and the CPU analyses)"),
        code("!python scripts/run_external_vindr.py --src {SRC} --tuned {TUNED} --finalized {FIN} --vindr-root {VD} "
             "--out /kaggle/working/results {SMOKE}" + EXTRA09),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_external_vindr.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'errors', 'analysis_errors', 'worker_exit_codes', 'job_errors', "
             "'dicom_failed', 'dicom_headers', 'vindr_images_used', 'findings_evaluated', 'vindr_majority_prevalence')}, indent=1, default=str))"),
        show_tabs(["T28b_vindr_macro_auroc.csv", "T28a_vindr_auroc_per_finding.csv", "T28c_vindr_paired_differences.csv",
                   "T28d_readers_vs_model.csv", "T28f_vindr_subgroups.csv", "T29a_deferral_nihval_to_vindr.csv",
                   "T29b_deferral_vindr_labelled.csv", "T29c_deferral_label_shift.csv", "T29d_deferral_accepted_vs_deferred.csv",
                   "T29e_deferral_scores_vindr.csv", "T30_vindr_pointing_game.csv"]),
        show_figs(["F17_external_vindr_auroc.png", "F18_vindr_readers_vs_model.png", "F19_vindr_deferral_transfer.png",
                   "F20_vindr_pointing_game.png"]),
    ]

if WHICH == "10":
    cells = [
        md("# MedAgent-FM · 10 final fixes\n\n"
           "GPU T4 x2, internet on. Inputs: outputs of **MedAgent-FM 01 open experiments**, **04 HPO** and **05 finalize**, "
           "the NIH ChestX-ray14 and IU X-ray datasets, and the competition **VinBigData Chest X-ray Abnormalities Detection** "
           "(its rules accepted by the account owner).\n\n"
           "1. Deferral by mean binary entropy instead of our threshold margin, which notebook 08 found the worst of five scores: "
           "robustness under corruption (T19e, from notebook 05's saved predictions) and accepted vs deferred cases on NIH test "
           "and IU (T21e).\n"
           "2. ResNet-50 retrained: two recipes (AdamW 1e-4 and 3e-4, up to 10 epochs, patience 3) on seed 13; the recipe with "
           "the higher NIH validation AUROC is trained on seeds 42 and 2026. Old vs new on NIH test, IU and VinDr (T32).\n"
           "3. VinDr age bands vs case mix: per-finding AUROC, a fixed finding set, clean negatives and reweighting to the pooled "
           "number of other findings (T31, T31b).\n\n"
           "Competition rules: non-commercial research use, no redistribution. Decoded images, per-image labels and "
           "predictions stay in /tmp; only aggregate tables are saved. Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n" + FIND_FIN + "\n"
             "SMOKE = '' if GPU else '--max-images 600 --max-vindr 300 --max-train 200 --n-boot 50 --no-pretrained'\n"
             "print('smoke args:', SMOKE or '(none: full run)')"),
        code("!pip install -q pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg 2>&1 | tail -2\n"
             "import pydicom; print('pydicom', pydicom.__version__)"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 3-4 h on GPU: ResNet-50 recipes on both GPUs while the CPU decodes the DICOMs, then the chosen "
           "recipe on two more seeds, VinDr inference and the CPU analyses)"),
        code("!python scripts/run_final_fixes.py --src {SRC} --tuned {TUNED} --finalized {FIN} --vindr-root {VD} "
             "--out /kaggle/working/results {SMOKE}"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_final_fixes.json'))\n"
             "print(json.dumps({k: s.get(k) for k in ('wall_clock_hours', 'errors', 'worker_exit_codes', 'job_errors', "
             "'dicom_failed', 'chosen_resnet50_recipe')}, indent=1, default=str))"),
        show_tabs(["T19e_robustness_deferral_entropy.csv", "T21e_deferral_entropy_nih_iu.csv", "T32_resnet50_retrained.csv",
                   "T31_vindr_age_casemix.csv", "T31b_vindr_age_per_finding.csv"]),
    ]

if WHICH == "11":
    cells = [
        md("# MedAgent-FM · 11 revision analyses\n\n"
           "GPU T4 x2, internet on. Inputs: outputs of **MedAgent-FM 01 open experiments**, **04 HPO** and **05 finalize**, "
           "the NIH ChestX-ray14 and IU X-ray datasets, and the competition **VinBigData Chest X-ray Abnormalities Detection** "
           "(its rules accepted by the account owner).\n\n"
           "Analyses requested by two pre-submission reviews (scripts/run_revision.py): operating points at the frozen NIH thresholds "
           "on NIH, IU and VinDr (T33); calibration slopes (T34); VinDr reference standards on one finding set (T35); reader agreement "
           "and counts (T36); the VinDr age gap with a CI (T37); deferral with pre-specified targets, one image per patient and "
           "missed critical findings (T38); split counts for notebook 09's T29a; saliency statistics with Holm and cluster-bootstrap "
           "intervals, occlusion ties and a position baseline (T39); and four NIH example radiographs through the pipeline.\n\n"
           "Competition rules: non-commercial research use, no redistribution. Decoded VinDr images, per-image labels and "
           "predictions stay in /tmp; only aggregate tables leave the run. NIH ChestX-ray14 is public. Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n" + FIND_FIN),
        code("!pip install -q pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg 2>&1 | tail -2\n"
             "import pydicom; print('pydicom', pydicom.__version__)"),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 1.5-2.5 h: the CPU decodes the 15,000 DICOMs while the GPUs wait, then VinDr inference, saliency "
           "maps on VinDr and the NIH examples, then the CPU analyses)"),
        code("!python scripts/run_revision.py --src {SRC} --tuned {TUNED} --finalized {FIN} --vindr-root {VD} --out /kaggle/working/results"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_revision.json'))\n"
             "print(json.dumps({k: v for k, v in s.items() if k not in ('pre_specified',)}, indent=1, default=str)[:4000])"),
        show_tabs(["T33_frozen_threshold_operating_points.csv", "T35_vindr_reference_common_findings.csv", "T36_reader_agreement_counts.csv",
                   "T37_vindr_age_gap.csv", "T29a_counts.csv", "T39_saliency_statistics.csv"]),
        code("import pandas as pd\nt = pd.read_csv('/kaggle/working/results/tables/T38_deferral_fixed_targets.csv')\n"
             "print(t[t.score == 'mean binary entropy'].round(4).to_string())"),
    ]

if WHICH == "12":
    FIND_FIN12 = ("fin = [os.path.dirname(h) for h in glob.glob('/kaggle/input/**/results/summary_finalize.json', recursive=True)]\n"
                  "print('nb05:', fin)\nassert len(fin) == 1, 'attach exactly one output of MedAgent-FM 05 finalize'\nFIN = fin[0]\n"
                  "ev = glob.glob('/kaggle/input/**/evidence_vlm.csv', recursive=True)\n"
                  "print('Qwen evidence files:', ev or 'none attached: notebook 12 will rerun the test (internet on)')")
    cells = [
        md("# MedAgent-FM · 12 audit analyses\n\n"
           "GPU T4 x2, internet on. Inputs: outputs of **MedAgent-FM 01 open experiments**, **04 HPO** and **05 finalize**, the NIH "
           "ChestX-ray14 dataset and, if available, the output of the notebook that ran the Qwen evidence test (06 or 07). No VinDr data.\n\n"
           "Analyses for the 20-phase audit (scripts/run_revision2.py): saliency across three training seeds (T40), per-finding "
           "pointing hit rates (T41), deletion and insertion curves (T42), the paired Qwen evidence test (T43), white-box PGD "
           "against the deployed ensemble with deferral (T44) and NIH test subgroups (T45). Research code; not for clinical use."),
        code(FIND_SRC + "\n" + FIND_TUNED + "\n" + FIND_FIN12),
        md("## 1 · Write the package"),
    ] + write_cells + [
        code("%cd /kaggle/working/medagent-fm\n!python -m pytest tests -q"),
        md("## 2 · Run (about 1.5-2.5 h: saliency across seeds and PGD on one GPU, deletion curves on the other, then the tables)"),
        code("!python scripts/run_revision2.py --src {SRC} --tuned {TUNED} --finalized {FIN} --out /kaggle/working/results"),
        md("## 3 · Results"),
        code("s = json.load(open('/kaggle/working/results/summary_revision2.json'))\n"
             "print(json.dumps({k: v for k, v in s.items() if k not in ('pre_specified',)}, indent=1, default=str)[:4000])"),
        show_tabs(["T40_saliency_seed_variability.csv", "T42_deletion_insertion.csv", "T43_evidence_paired.csv",
                   "T44_adversarial_pgd.csv", "T45_nih_subgroups.csv"]),
    ]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
out = ROOT / "notebooks" / {"01": "01_medagent_fm_open_experiments.ipynb", "02": "02_medagent_fm_reanalysis.ipynb",
                             "03": "03_medagent_fm_saliency_fusion.ipynb", "04": "04_medagent_fm_hpo.ipynb",
                             "05": "05_medagent_fm_finalize.ipynb", "06": "06_medagent_fm_foundation_models.ipynb",
                             "07": "07_medagent_fm_fixes.ipynb", "07b": "07b_medagent_fm_conformal_cpu.ipynb",
                             "08": "08_medagent_fm_extras.ipynb", "09": "09_medagent_fm_external_vindr.ipynb", "09b": "09b_medagent_fm_vindr_more_encoders.ipynb",
                             "10": "10_medagent_fm_final_fixes.ipynb", "11": "11_medagent_fm_revision.ipynb",
                             "12": "12_medagent_fm_audit.ipynb"}.get(
    WHICH, "00_medagent_fm_kaggle_setup.ipynb")
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
