# Experiments dashboard

All numbers: NIH ChestX-ray14, official test list (25,596 images), mean AUROC over 14 findings, patient-level bootstrap 95% CI. Generated from the Kaggle result tables in `results/kaggle/`.

| Notebook (Kaggle run) | Experiment | Model | Seeds | Single-seed mean (SD) | 3-seed ensemble [95% CI] | Source |
|---|---|---|---|---|---|---|
| 01 (379709872) | Stage A fine-tuning, 224 px | ConvNeXt-T | 3 | 0.8130 (0.0011) | 0.8215 [0.8152, 0.8270] | T1 |
| 01 (379709872) | Stage A fine-tuning, 224 px | DenseNet-121 | 3 | 0.8073 (0.0012) | 0.8158 [0.8088, 0.8217] | T1 |
| 01 (379709872) | Stage A fine-tuning, 224 px | Swin-T | 3 | 0.8040 (0.0021) | 0.8097 [0.8023, 0.8162] | T1 |
| 01 (379709872) | Stage A fine-tuning, 224 px | DINOv2 ViT-B/14 | 3 | 0.8015 (0.0006) | 0.8080 [0.8009, 0.8145] | T1 |
| 01 (379709872) | Stage A fine-tuning, 224 px | ViT-B/16 | 3 | 0.7989 (0.0015) | 0.8066 [0.7996, 0.8125] | T1 |
| 01 (379709872) | Stage A fine-tuning, 224 px | ResNet-50 | 3 | 0.7758 (0.0017) | 0.7860 [0.7782, 0.7928] | T1 |
| 10 (383038202) | ResNet-50 retrained (AdamW 3e-4, up to 10 epochs, patience 3), 224 px | ResNet-50 | 3 | 0.7788 (0.0024) | 0.7930 [0.7853, 0.7997] | T32 |
| 04 (381638279) | Optuna-tuned recipe, 320 px | ConvNeXt-T | 3 | 0.8163 | 0.8257 [0.8193, 0.8315] | T14c |
| 03 (381637348) | Metadata fusion | Frozen ConvNeXt-T, image-only head | 3 | 0.8070 (0.0013) | 0.8164 [0.8099, 0.8227] | T12 |
| 03 (381637348) | Metadata fusion | Frozen ConvNeXt-T, cross-attention metadata head | 3 | 0.8101 (0.0019) | 0.8197 [0.8132, 0.8255] | T12 |

Tuned vs Stage-A ConvNeXt-T ensemble: +0.0042 [+0.0011, +0.0074] (T14c).

## Notebooks 05–10

- 05 finalize (run 382396933, done): T16–T21 in `results/kaggle/nb05_run382396933/`.
- 06 foundation models (run 382397561, done): T23–T24b in `results/kaggle/nb06_run382397561/`. Its probe table T22 is superseded by notebook 07.
- 07b conformal on CPU (run 382568027, done): T20 designs and T20b in `results/kaggle/nb07b_run382568027/`.
- 07 fixes on GPU (run 382559030, done): refitted probes T22, T22a and F13 in `results/kaggle/nb07_run382559030/`.
- 08 extras (run 382872509, done): deferral under shift and fine-tuning at 1% and 10% labels, T26–T27c and F15 in `results/kaggle/nb08_run382872509/`.
- 09 external VinDr (run 382888346, done): VinDr-CXR external test, readers vs model, deferral transfer, pointing game, T28–T30 and F16–F20 in `results/kaggle/nb09_run382888346/`.
- 09b more encoders (run 383016867, done): BiomedCLIP, CLIP and TorchXRayVision probes on VinDr, T28b–c in `results/kaggle/nb09b_run383016867/`; F17 redrawn with them.
- 10 final fixes (run 383038202, done): entropy deferral under corruption and on IU (T19e, T21e, F21), ResNet-50 retrained (T32), VinDr age vs case mix (T31, T31b, F22) in `results/kaggle/nb10_run383038202/`.

External test (VinDr-CXR, 9 shared findings, majority of 3 readers): tuned ConvNeXt-T 0.904 [0.897, 0.911]; retrained ResNet-50 0.847 [0.838, 0.856]; best uncontaminated probe BiomedCLIP 0.801 [0.791, 0.810].

Findings and interpretation: `docs/RESULTS.md`.

## Published comparison

See `docs/published_comparison.md`, `results/literature/T25*.csv` and `results/literature/F14_published_vs_ours_official_split.png`.
