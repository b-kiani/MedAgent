# MedAgent-FM

**Agentic multimodal foundation models for explainable clinical reasoning across chest radiographs, radiology reports and EHR data.**

Research code. Not a medical device. Outputs are not clinical advice.

## Status (15 December 2026)

| Phase | State |
|---|---|
| Literature review, comparable systems, gap analysis | Done: `docs/research_gap_report.md`, `docs/published_comparison.md` |
| Dataset discovery and licensing | Done: `docs/dataset_catalog.xlsx`, `configs/datasets.yaml` |
| Data pipeline, encoders, fusion, 8-agent orchestrator, XAI, statistics | Implemented and tested: `src/medagent_fm/`, `tests/` (12 tests) |
| Open-data experiments (NIH ChestX-ray14, IU X-ray, VinDr-CXR) | **Done**: 11 Kaggle runs (notebooks 01–10, account bcau2025, GPU T4 x2). Tables and figures in `results/kaggle/`, findings in `docs/RESULTS.md`, run index in `experiments/experiments_dashboard.md` |
| Paper framing | Audit paper: `docs/PAPER_FRAMING.md` (title, draft abstract, claims with their evidence) |
| EHR fusion, prognosis, report generation | Need credentialed MIMIC data on local or institutional compute: `docs/MIMIC_STAGE_B.md` |

Headline numbers (details and intervals in `docs/RESULTS.md`): tuned ConvNeXt-T 0.826 macro AUROC on the official NIH
test list (inside the published range, not a new state of the art), 0.863 on IU and 0.904 on VinDr-CXR (9 shared
findings, never used for training). The audit's main findings concern saliency methods, fusion controls, deferral
guarantees under case-mix and acquisition shift, and frozen foundation models versus fine-tuning.

## Repository layout

```
configs/        dataset access plan, experiment grid (phase 1)
docs/           RESULTS.md, PAPER_FRAMING.md, published_comparison.md, research gap report, dataset catalog, MIMIC plan
kaggle/         kernel-metadata.json for the setup notebook
notebooks/      00-10 Kaggle notebooks (self-contained; each writes the package into /kaggle/working)
scripts/        run_open_experiments.py (01), reanalyze.py (02), run_stage_bd.py (03), run_hpo.py (04),
                run_finalize.py (05), run_fm_benchmark.py (06), run_fixes.py (07), run_extras.py (08),
                run_external_vindr.py (09, 09b), run_final_fixes.py (10), run_mimic_stage_b.py (local MIMIC),
                build_kaggle_notebook.py
src/medagent_fm/
  data/         data_pipeline.py (unified manifest + QA), datasets.py, cache.py, vindr.py (VinDr DICOM reader, label mapping)
  models/       encoders.py (timm / BiomedCLIP / RAD-DINO / CXR-BERT / EHR MLP), fusion.py (concat, gated, cross-attention, hierarchical)
  agents/       orchestrator.py (8 agents on a blackboard, JSON audit trace, abstention)
  xai/          explain.py (Grad-CAM, occlusion counterfactual, modality attribution, SHAP)
  eval/         metrics.py (AUROC/AUPRC/F1, ECE, AURC, patient bootstrap CI, DeLong, Holm, Dice/IoU/HD95)
  utils/        repro.py (seeds, hardware log, run tracker, atomic resumable checkpoints)
tests/          CPU smoke tests (no data needed)
results/kaggle/ aggregate tables and figures of every Kaggle run (no VinDr images, labels or per-image predictions)
experiments/    experiments_dashboard.md
```

## Quick start on Kaggle

1. Open the private notebook **MedAgent-FM 00 Kaggle setup** in your Kaggle account. These datasets are already attached:
   - NIH Chest X-rays
   - Chest X-rays (Indiana University)
   - MIMIC-IV Clinical Database Demo
   - BraTS2020
   - LUNA16
   - MosMedData
2. **Run All** on CPU. This writes the package, runs the smoke tests and builds `/kaggle/working/manifests/*` (manifests, image-QA tables, PHI scans and data cards).
3. Optional: set **Accelerator → GPU T4 x2** and rerun the last section for a short DenseNet-121 baseline. Full Stage-A runs are listed in `configs/experiments_phase1.yaml`. The weekly GPU quota is about 30 h and sessions stop at 12 h. Resume with `--resume .../checkpoints/last.pt`.
4. External tests: join **RSNA Pneumonia**, **VinBigData Chest X-ray** and (optionally) **SIIM COVID-19** on Kaggle, accept each competition's rules yourself, then add them as inputs.

## Local or institutional run (credentialed data)

MIMIC-CXR-JPG, MIMIC-IV, CheXpert and UK Biobank must **not** be uploaded to Kaggle or any other online platform. Their data-use agreements forbid sharing access with third parties. The `mimic_cxr` adapter refuses to run inside a Kaggle kernel.

```bash
pip install -r requirements.txt
python -m pytest tests -q
PYTHONPATH=src python -m medagent_fm.data.data_pipeline --dataset mimic_cxr --root /data/mimic-cxr-jpg --out manifests/
PYTHONPATH=src python -m medagent_fm.data.data_pipeline --dataset mimic_demo --root /data/mimic-iv --out manifests/
python scripts/train_image_baseline.py --manifest manifests/mimic_cxr_manifest.parquet --encoder densenet121 --out experiments/
```

## Reproducibility

Every run writes the following to `experiments/<run_id>/`:

- `config.json`
- `environment.json`: seed, library versions, GPU/TPU, Kaggle run type
- `metrics.jsonl`
- `checkpoints/last.pt` and `checkpoints/best.pt`
- `test_predictions.npz`
- `test_metrics.json`: includes a patient-level bootstrap 95% CI

Run IDs encode a hash of the configuration and the seed.

## Reproducing the paper

Every number in the manuscript comes from the aggregate tables in `results/kaggle/<notebook>_run<id>/`, written by
the Kaggle notebooks in `notebooks/` (run IDs in `docs/RESULTS.md`). To rerun a notebook, import it into Kaggle,
attach the inputs listed in its first cell, choose GPU T4 x2 and run all. The VinBigData competition data require
each user to accept the competition rules on Kaggle; they cannot be redistributed, so no VinDr image, label or
per-image prediction is stored in this repository.

## Citation

See `CITATION.cff`. The accompanying manuscript is in preparation.

## Licence

Code: MIT (see `LICENSE`). Data are **not** covered by the code licence; each dataset keeps its own licence (`docs/dataset_catalog.xlsx`).
