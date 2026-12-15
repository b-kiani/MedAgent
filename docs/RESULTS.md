# MedAgent-FM: results of the open-data experiments (notebooks 01–10)

All results come from Kaggle runs on account bcau2025 (GPU T4 x2). They use NIH ChestX-ray14 on its official
patient-wise test list (25,596 images, 14 findings) and the Indiana University (IU) X-ray set as an external test.
Unless stated otherwise, AUROC is the mean over the 14 findings, and intervals are patient-level bootstrap 95% CIs.
Tables live in `results/kaggle/<notebook>_run<id>/`. The comparison with published work is in
`docs/published_comparison.md`; the proposed framing of the paper as an audit is in `docs/PAPER_FRAMING.md`.

| Notebook | Kaggle run | Wall clock | What it adds |
|---|---|---|---|
| 01 open experiments | 379709872 | 8.0 h | Six encoders fine-tuned at 224 px, 3 seeds each (T1–T11) |
| 03 saliency, fusion | 381637348 | 0.9 h | Pointing game, occlusion, metadata fusion (T9, T12–T15) |
| 04 HPO | 381638279 | 5.6 h | 31 Optuna trials; tuned ConvNeXt-T at 320 px (T14) |
| 05 finalize | 382396933 | 2.5 h | Resolution ablation, saliency methods, fusion control, robustness, risk-controlled deferral (T16–T21) |
| 06 foundation models | 382397561 | 1.1 h | Frozen foundation-model probes, zero-shot, VLM evidence test (T22–T24b) |
| 07b conformal (CPU) | 382568027 | 2 min | Deferral calibration designs and validation–test shift (T20, T20b) |
| 07 fixes | 382559030 | 1.4 h | Probes refitted with L-BFGS, TorchXRayVision in fp32 (T22, T22a, F13) |
| 08 extras | 382872509 | 1.4 h | Deferral under shift: labelled deployment patients, label-shift reweighting, five deferral scores; fine-tuning at 1% and 10% labels (T26–T27c, F15) |
| 09 external VinDr | 382888346 | 2.7 h | VinDr-CXR external test, radiologists vs model, deferral transfer, pointing game on VinDr boxes; T27c intervals recomputed (T28–T30, F16–F20) |
| 09b more encoders | 383016867 | 2.1 h | BiomedCLIP, CLIP and TorchXRayVision probes on VinDr (missing from 09: packages not installed) (T28b, T28c; F17 updated) |
| 10 final fixes | 383038202 | 2.4 h | Deferral by mean entropy under corruption and on IU (T19e, T21e, F21); ResNet-50 retrained (T32); VinDr age vs case mix (T31, T31b, F22) |

## 1. Classification

- **Best model:** ConvNeXt-T with the tuned recipe at 320 px. The 3-seed ensemble reaches 0.8257 [0.8187, 0.8312]
  and a single seed averages 0.8163. On the external IU set it reaches 0.8634.
- **Encoder comparison (224 px, one shared recipe):** ConvNeXt-T 0.8215 > DenseNet-121 0.8158 > Swin-T 0.8097 >
  DINOv2 ViT-B/14 0.8080 > ViT-B/16 0.8066 > ResNet-50 0.7860 (3-seed ensembles).
- **Where the HPO gain comes from (T16):** the tuned hyperparameters alone, at 224 px, change nothing
  (+0.0003 [−0.0019, 0.0025], p = 0.86). Moving the same recipe from 224 to 320 px adds +0.0039 [0.0017, 0.0061].
  The whole gain of notebook 04 is therefore a resolution effect. Notebook 04's fANOVA importance ranked weight
  decay first, and this ablation shows that ranking was misleading. The 320 px model is also less calibrated
  before temperature scaling (ECE 0.017 vs 0.011; 0.014 after scaling).
- **Against published work:** inside the 2019–2022 range for the official split (0.806–0.822 for single models),
  0.004 below the best verified model (MAE-pretrained ViT-B, 0.830). It is not a new state of the art.
  Our ResNet-50 was 0.041 below a well-tuned published ResNet-50 (0.817). **Retrained in notebook 10 (T32):** all
  three Stage A runs had hit the 5-epoch limit. With up to 10 epochs and patience 3, AdamW 3e-4 beat 1e-4 on
  validation (0.820 vs 0.804) and stopped at epochs 8–9. The 3-seed ensemble rises from 0.786 to 0.793 [0.785, 0.800],
  +0.007 [0.005, 0.009] (IU 0.823 vs 0.818; VinDr +0.006 [0.001, 0.011]). It stays the weakest encoder, 0.028
  [0.025, 0.032] below ConvNeXt-T on NIH and 0.053 on VinDr, and 0.038 below the published single-model number. The
  encoder ranking is not an artefact of stopping ResNet-50 early.

## 2. Explanations: the saliency method changes the conclusion (T17, F10)

Pointing game on 984 expert boxes (chance 0.075), with an occlusion test comparing the salient region against the
same mask moved elsewhere in the image:

| Encoder | Grad-CAM | Grad-CAM++ | Integrated Gradients | Attention rollout |
|---|---|---|---|---|
| ConvNeXt-T tuned (320 px) | **0.553** [0.521, 0.584] | 0.547 | 0.487 (worse, Holm) | – |
| ConvNeXt-T (224 px) | 0.511 | 0.470 (worse, Holm) | 0.482 | – |
| DenseNet-121 | 0.310 | 0.359 (better, Holm) | 0.448 (better, Holm) | – |
| DINOv2 ViT-B/14 | 0.481 | 0.364 (worse, Holm) | 0.440 | 0.005 (below chance) |
| ViT-B/16 | 0.130 | 0.102 (worse, Holm) | 0.428 (better, Holm) | 0.155 |

- For ViT-B, Grad-CAM is not faithful. Masking its salient region hurts the prediction less than masking a moved
  copy of the same region in 96% of images, so only 4% pass the occlusion test. Integrated Gradients for the same
  model passes in 97% of images and finds the box 43% of the time.
- Attention rollout is not a usable explanation here. For DINOv2 it hits the box less often than chance does.
- So the ranking of encoders by explanation quality depends on the saliency method. A paper that compares encoders
  with a single method (usually Grad-CAM) can reverse the ranking for transformers. The higher-resolution tuned
  ConvNeXt-T gives the best localisation of all.

## 3. Metadata fusion: a capacity-matched control (T18)

The total gain of the cross-attention fusion head over the image-only head is +0.0035 [0.0019, 0.0054]. A head of
the same size, trained with all metadata masked, gets +0.0023 [0.0010, 0.0037] by itself. The metadata adds only
+0.0012 [0.0003, 0.0023] at matched capacity. All three effects are significant after Holm correction. Fusion
gains should be reported against a capacity-matched head; otherwise about two thirds of the reported gain is
head capacity.

## 4. Robustness to acquisition shift (T19, F11; 10,000 test images, 7 corruptions x 2 severities)

- Contrast, gamma and small rotations cost little (≤ 0.024 AUROC). Noise, blur, JPEG and low resolution cost the
  most: at severity 2 the drops are 0.06–0.14.
- The 320 px model is better on clean images (0.828 vs 0.821 on this subset) but less robust. Its losses at
  severity 2 are larger: noise −0.136 vs −0.102, blur −0.101 vs −0.071, JPEG −0.098 vs −0.074. It ends below the
  224 px model under all three. Resolution buys accuracy at the cost of robustness.
- The deferral rule responds to noise: deferrals rise from 24% to 42% for the 320 px model at noise severity 2.
  It does not respond to blur. At blur severity 2 the 320 px model defers 22% of cases, fewer than on clean
  images, while its AUROC drops by 0.10. A confidence-based deferral rule cannot be trusted to flag every shift.
  Calibration error rises 2–3 fold under the strong corruptions.
- **The better deferral score is worse under corruption (notebook 10, T19e, F21).** Mean binary entropy, which ranks
  cases better than our threshold margin (section 5), was given the same rule: defer below the 20th percentile of
  the score on NIH validation. It ranks better in all 15 conditions for both models (lower AURC everywhere; tuned
  model clean 0.197 vs 0.273). But the share it defers falls as the corruption gets worse: for the tuned model 46%
  of clean cases, 1.8% under strong noise, 0.9% under strong blur, 9% at low resolution and 13% under strong JPEG,
  the four corruptions that cost the most AUROC (0.06–0.14 at severity 2). Across conditions its deferral rate tracks the AUROC loss in the wrong direction
  (Spearman 0.93 between the AUROC change and the deferral rate; 0.83 for Stage A), whereas the margin score defers
  more as AUROC falls (−0.53 tuned, −0.86 Stage A). Degraded images look confidently normal. Neither score is an
  acquisition-shift detector; the QA agent needs a separate image-quality or out-of-distribution check.

## 5. Deferral with a finite-sample guarantee: it holds only on exchangeable data (T20, T20b, F12b, T21)

The QA agent defers a case when its most borderline finding lies too close to its threshold. Selective risk control
(Hoeffding–Bentkus p-values, Bonferroni over 20 coverage levels, δ = 0.1) picks the deferral threshold so that, with
probability at least 0.9, the error of accepted cases stays below a target. Notebook 07b ran it under two
calibration designs, with 200 random patient splits each:

| Calibration data | Worst violation rate (allowed ≤ 0.10) | Coverage of accepted cases |
|---|---|---|
| Half of the NIH test patients; the other half is evaluated (exchangeable) | 0.055 (Stage A), 0.040 (tuned) | 72% → 29% as the target tightens by 0.05 |
| NIH validation patients; the whole test list is evaluated (as in notebook 05) | 1.00 for every target below the test risk | 100% (defers nothing) |

- With exchangeable calibration data the guarantee holds at every target. Tightening the target from the
  full-coverage risk (0.342) by 0.05 lowers the accepted-case error to 0.263 and keeps 29% of cases (Stage A).
- With validation data it fails completely. The reason is a strong case-mix shift between the official
  validation and test lists (T20b). Validation patients carry 0.62 positive findings per image and 41% have any
  finding; test patients carry 1.06 and 61%. The per-case error at full coverage is 0.214 on validation and 0.342
  on test. Calibrated on validation, the rule certifies accepting everything, at error levels the test list does
  not reach.
- So a deferral guarantee must be calibrated on data from the deployment distribution. The official NIH split is a
  natural, quantifiable example of how a "guaranteed" deferral rule fails silently under case-mix shift.
- Simple deferral at a validation-chosen 20% rate (T21): 24% of NIH test cases and 24–25% of IU cases are deferred.
  Accepted cases are more accurate than deferred ones, on IU 0.844 vs 0.760 (Stage A) and 0.836 vs 0.734 (tuned).
- The same rule with mean binary entropy (notebook 10, T21e) separates accepted from deferred cases far more sharply:
  on IU 0.846 vs 0.531 (Stage A) and 0.840 vs 0.521 (tuned); on NIH test 0.766 vs 0.546 and 0.755 vs 0.549. AURC
  falls from 0.282 to 0.208 on NIH test and from 0.119 to 0.080 on IU (Stage A). But the share deferred is far less
  stable: 46–50% on NIH test and 7–9% on IU at the same validation cut, against 24–25% on both with the margin score.
  A fixed threshold does not give a fixed reading workload at a new site.

**What restores it (notebook 08, 200 random splits each, δ = 0.1).**

- *Labelled deployment patients (T27a).* Calibrating on n labelled NIH test patients and evaluating on the rest
  keeps the guarantee at every n (worst violation 0.035). What n buys is coverage. At a target 0.02 below the
  full-coverage risk (Stage A): 25 patients certify anything in only 7.5% of splits (mean coverage 1.7%); 100
  patients, 72% of splits (14%); 200 patients, 98.5% (27%); 400, 35%; 800, 42%; 1,400, 47%. The tuned model needs
  about the same (200 patients: 20%; 1,400: 44%). About 200 labelled patients from the deployment site make the
  guarantee usable.
- *Label-shift reweighting does not explain the failure (T27b).* Weighting validation cases so that their
  distribution of positive-label counts (0, 1, 2, 3+) matches the true test distribution still gives violation
  1.0. The validation–test shift is not a shift in label counts alone. BBSE weights estimated without test labels
  did give violation 0–0.01 (coverage 29–39% Stage A, 16–21% tuned), but for the wrong reason: BBSE put 55–57% of
  test cases in the 3+ bin against 11% in truth (T27b_priors). That inflated the weighted validation risk from
  0.21 to 0.30, so the rule became conservative by accident. It must not be reported as a correction.
- *The deferral score matters more than the guarantee (T27c).* Our score, the smallest distance of any finding to
  its threshold, is the worst of five. Area under the risk–coverage curve (lower is better; oracle 0.179) for
  Stage A: ours 0.276, mean threshold margin 0.235, seed disagreement 0.212, mean max-probability 0.208, mean
  binary entropy 0.201. At 50% coverage the accepted error is 0.305 with ours and 0.223 with entropy. Under the
  same guarantee (calibrated on test halves, target 0.02 below full risk) entropy accepts 82% of cases and ours
  47%, both with violation ≤ 0.01. The tuned model shows the same order (0.275 vs 0.199; 83% vs 44%). The QA agent
  should defer on mean binary entropy. The run's bootstrap intervals for these differences are blank because of a
  0/0 in the bootstrap (fixed). Notebook 09 recomputed them: entropy minus ours is −0.075 [−0.078, −0.072]
  (Stage A) and −0.076 [−0.079, −0.073] (tuned), and every other score also beats ours (F16). T19 and T21 used
  our score and would change with entropy.

## 6. Foundation models (T22, T22a, F13 from notebook 07; T23–T24b from notebook 06)

**Linear probes on frozen features.** Probes are refitted with full-batch L-BFGS, with the L2 strength chosen on
validation. Mean AUROC on the NIH test list (1% and 10% labels: mean of 3 patient-wise draws):

| Encoder (pretraining) | 1% labels | 10% labels | 100% labels | IU, 100% |
|---|---|---|---|---|
| RAD-DINO (chest X-ray, self-supervised; saw all NIH images, no labels)* | 0.676 | 0.767 | 0.803 | 0.834 |
| BiomedCLIP (PMC figure–caption pairs) | 0.664 | 0.726 | 0.747 | 0.778 |
| DINOv2 ViT-B/14 (web images, self-supervised) | 0.615 | 0.697 | 0.745 | 0.754 |
| ImageNet ConvNeXt-T (supervised) | 0.594 | 0.676 | 0.730 | 0.749 |
| TorchXRayVision DenseNet (CheXpert, supervised) | 0.616 | 0.677 | 0.714 | 0.743 |
| CLIP ViT-B/16 (web image–text pairs) | 0.584 | 0.655 | 0.706 | 0.711 |
| TorchXRayVision DenseNet (MIMIC-CXR, supervised) | 0.591 | 0.654 | 0.693 | 0.725 |
| Fine-tuned ConvNeXt-T, all layers (reference) | – | – | 0.8215 / 0.8257 tuned | 0.860 / 0.863 |

\* optimistic: its pretraining saw the NIH test images, though without labels.

- Among encoders whose pretraining did not include NIH, BiomedCLIP gives the best features. It leads at 1% and 10%
  labels, and at 100% it is +0.017 [0.011, 0.023] above the ImageNet probe, with DINOv2 at +0.015 [0.011, 0.019].
- Chest X-ray pretraining alone is not enough. The supervised TorchXRayVision DenseNets give worse frozen features
  than ImageNet ConvNeXt-T: −0.016 [−0.023, −0.009] for CheXpert and −0.038 [−0.045, −0.031] for MIMIC-CXR.
- With all NIH labels no uncontaminated frozen probe reaches fine-tuning. The best (0.747) is 0.075 below the
  fine-tuned ConvNeXt-T ensemble. It is about level with the first published ChestX-ray14 baseline (0.745, Wang 2017).
- **Fine-tuning vs frozen probes on the same patients (notebook 08, T26, F15).** ConvNeXt-T fine-tuned with the
  tuned hyperparameters at 224 px on the same 1% and 10% patient draws as the probes (3 draws; the 100% point is one
  notebook 05 run, seed 13):

  | Labels | Fine-tuned ConvNeXt-T | RAD-DINO probe* | BiomedCLIP probe | DINOv2 probe | ImageNet ConvNeXt-T probe |
  |---|---|---|---|---|---|
  | 1% | 0.602 ± 0.020 | 0.675 | 0.664 | 0.615 | 0.594 |
  | 10% | 0.733 ± 0.004 | 0.767 | 0.726 | 0.698 | 0.676 |
  | 100% | 0.807 | 0.803 | 0.747 | 0.745 | 0.730 |

  With 1% of the labelled training patients fine-tuning loses to the BiomedCLIP probe by 0.062 (every
  draw's 95% CI below zero) and to the RAD-DINO probe by 0.073. At 10% it ties BiomedCLIP (+0.006, CI includes 0 in
  2 of 3 draws), still trails RAD-DINO by 0.035, and beats DINOv2 (+0.035) and ImageNet features (+0.056). At 100%
  it ties RAD-DINO (+0.004 [−0.001, 0.008]) and beats every uncontaminated probe by 0.06–0.08. Fine-tuning only
  pays once there are thousands of labelled patients.
- Notebook 06's probes had been badly under-optimised. Refitting raised them by 0.05–0.10 at 1% labels,
  0.11–0.18 at 10% and 0.01–0.09 at 100%. Notebook 06's T22 must not be used.
- **Zero-shot (T23):** CLIP is at chance (0.515). BiomedCLIP reaches 0.644 on NIH and 0.745 on IU. The published
  CXR-specific KAD reaches 0.789 at 224 px.
- **Does the model use the lesion? (T24):** masking the expert box lowers the fine-tuned classifier's probability by
  0.109, against 0.027 for the moved mask. The drop is larger for the box in 81% of boxes. For Qwen2.5-VL-3B the
  drops are 0.020 vs 0.0015, larger for the box in only 58% of boxes. Its zero-shot AUROC on boxed findings is
  0.44–0.64 (T24b), about chance. A small general VLM neither detects these findings nor depends on the lesion
  region, so its explanations cannot be trusted for chest X-ray findings.

## 7. External test on VinDr-CXR (notebook 09; T28–T30, F16–F20)

**Data.** The 15,000 labelled images of the Kaggle VinBigData competition, from VinDr-CXR
([Nguyen 2022](https://doi.org/10.1038/s41597-022-01498-w) (not read in full)): two Vietnamese hospitals, each image read
independently by 3 radiologists (all 15,000 images had exactly 3 readers; 0 DICOMs failed to decode). Nothing was
trained or tuned on them: every threshold, temperature and deferral rule comes from NIH validation. Nine VinDr
findings have an NIH counterpart. A finding counts as present when at least 2 of the 3 readers marked it; its
prevalence ranges from 0.4% (atelectasis, pneumothorax) to 12.1% (cardiomegaly), and 29.0% of images have at least
one of VinDr's 14 findings. Competition rules allow non-commercial research and forbid passing the data on, so only
aggregate tables left Kaggle (`results/kaggle/nb09_run382888346/`).

**Every NIH-trained model scores higher on VinDr than on NIH test (T28a–c, F17).** Macro AUROC over the 9 findings:

| Model | VinDr (majority of 3) | NIH test, same findings |
|---|---|---|
| ConvNeXt-T tuned, 320 px | 0.904 [0.897, 0.911] | 0.812 |
| ConvNeXt-T, Stage A | 0.900 | 0.809 |
| ConvNeXt-T tuned, 224 px | 0.895 | 0.809 |
| DenseNet-121 | 0.885 | 0.805 |
| Swin-T | 0.883 | 0.800 |
| DINOv2 ViT-B/14, fine-tuned | 0.876 | 0.800 |
| ViT-B/16 | 0.871 | 0.798 |
| RAD-DINO linear probe | 0.853 | 0.792 |
| ResNet-50 | 0.841 | 0.781 |
| DINOv2 linear probe | 0.731 | 0.727 |
| ImageNet ConvNeXt-T linear probe | 0.701 | 0.718 |

- The gain is not uniform. For the tuned model it is large for consolidation (0.755 on NIH test → 0.972 on VinDr),
  infiltration (0.706 → 0.876), nodule/mass (0.800 → 0.930), effusion (0.839 → 0.960) and pleural thickening
  (0.798 → 0.902), and near zero for cardiomegaly (0.903 → 0.905), fibrosis (0.843 → 0.861) and atelectasis
  (0.789 → 0.785). It also grows with a stricter reference: 0.874 when any one reader counts, 0.904 with the
  majority, 0.931 when all three must agree (8 findings). Higher AUROC on cleaner, reader-made labels fits the
  view that NIH's report-mined labels cap the internal AUROC. These data cannot separate that from VinDr's
  positives simply being more obvious; the finding definitions also differ between the datasets.
- Rankings hold and gaps widen. Every Stage A encoder trails ConvNeXt-T on both sets, by more on VinDr (ResNet-50
  −0.059 vs −0.028 on NIH; ViT-B/16 −0.028 vs −0.011; DenseNet-121 −0.015 vs −0.005; all Holm-significant).
  Tuning adds +0.004 [0.000, 0.008] over Stage A, and 320 px adds +0.009 [0.005, 0.013] over 224 px.
- **RAD-DINO's lead is not an artefact of seeing NIH.** Its released checkpoint was pretrained on MIMIC-CXR,
  CheXpert, NIH-CXR, PadChest and BRAX, not VinDr (model card of
  [Pérez-García 2025](https://doi.org/10.1038/s42256-024-00965-w) (not read in full)). On VinDr its probe beats the
  ImageNet probe by +0.151 [0.137, 0.166], twice its NIH margin (+0.074). It still trails the tuned fine-tuned
  model by −0.051 [−0.059, −0.043] (NIH −0.020).
- **The other frozen encoders (notebook 09b, T28b–c).** BiomedCLIP, CLIP and the TorchXRayVision probes had failed in
  notebook 09 (packages not installed) and were rerun. VinDr macro AUROC (NIH test, same 9 findings): BiomedCLIP
  0.801 [0.791, 0.810] (0.742), TorchXRayVision CheXpert 0.752 [0.739, 0.763] (0.714), CLIP 0.683 [0.669, 0.697]
  (0.690), TorchXRayVision MIMIC 0.644 [0.630, 0.657] (0.690). Against the ImageNet probe on VinDr: BiomedCLIP
  +0.100 [0.086, 0.114] (NIH +0.025), TorchXRayVision CheXpert +0.050 [0.035, 0.065] (NIH −0.003, not significant),
  CLIP −0.018 [−0.033, −0.004], TorchXRayVision MIMIC −0.057 [−0.072, −0.042]; all Holm-significant on VinDr.
  Encoders pretrained on medical images gain most at the new site, except the MIMIC-supervised DenseNet. The
  reference models reproduce notebook 09 (tuned 0.904). The best uncontaminated probe, BiomedCLIP, is 0.103 [0.093,
  0.112] below the fine-tuned model on VinDr (NIH 0.070).
- "Any abnormality" (any of VinDr's 14 findings, scored as 1 − Π(1 − p) over the 14 NIH outputs): 0.868 for the
  tuned model, although 5 of VinDr's findings have no NIH output.

**Radiologists vs model (T28d, F18).** Each reader is scored against the agreement of the other two (pooled over
readers); the model is scored on the same images. Readers work at very high specificity (0.973–0.999). At that
specificity the tuned model finds far fewer cases: cardiomegaly 0.25 vs 0.88, pneumothorax 0.11 vs 0.91, fibrosis
0.34 vs 0.83, effusion 0.73 vs 0.87. It falls short on 8 of 9 findings (bootstrap interval of the sensitivity or
specificity difference below 0); for consolidation the difference (−0.14 [−0.27, 0.01]) is not resolved. At the
readers' sensitivity its specificity is 0.74–0.99. This comparison favours the readers, whose own marks define
the reference, and the model was trained to NIH's finding definitions, not VinDr's; even so, a high AUROC does
not mean reader-level operating points. Three readers (R8, R9, R10) each read about 6,000–6,500 images; the
other readers each read under 2,000 (T28d_radiologists).

**Calibration and subgroups (T28e, T28f).** Expected calibration error rises from 0.014–0.024 on NIH test to
0.047–0.052 on VinDr; mean predicted probability 0.045–0.050 against an observed prevalence of 0.039. NIH-validation
temperature scaling does not help, so the miscalibration comes from the prevalence shift, not from the confidence
scale. Sex is recorded for 49% of images and age for 25%; no manufacturer tag survives de-identification. The tuned
model performs alike for men and women (0.872 vs 0.865, overlapping intervals) and declines with age: 0.922 under
40, 0.868 at 40–59, 0.810 at 60 and over, as the share of images with any mapped finding rises from 23% to 75%.

**Most of the age decline is case mix (notebook 10, T31, T31b, F22).** 3,760 images carry an age (854 under 40, 1,265
at 40–59, 1,641 at 60 and over). Over the 7 findings with at least 10 positives and 10 negatives in every band, the
tuned model's macro AUROC falls from 0.922 [0.904, 0.939] under 40 to 0.859 [0.846, 0.872] at 60 and over (−0.063).
Older patients carry more co-existing findings, among positives and negatives alike. Weighting each band's positives
and negatives to the pooled distribution of the number of other findings (0, 1, 2, 3+) leaves 0.887 [0.862, 0.910]
against 0.870 [0.856, 0.886] (−0.017, overlapping intervals). Restricting negatives to images with no VinDr finding
leaves a gap of −0.042 (0.944 vs 0.903). Stage A ConvNeXt-T behaves the same (−0.060, −0.016 reweighted). So about
three quarters of the drop comes from harder cases, not from age itself. Pleural thickening loses most (−0.152 with
all negatives, −0.071 with clean ones); fibrosis and effusion lose 0.087 each, nearly all of it case mix (−0.009 and
−0.026 with clean negatives). Atelectasis has too few positives under 40 to compare (16 at 60 and over, AUROC 0.47).

**Deferral transfer (T29a–e, F19, F16).** Loss here is the share of wrong calls over the 9 shared findings.
- The rule calibrated on NIH validation fails on NIH test (violation 1.0) but holds on VinDr (violation 0 at every
  target; 44–52% of cases accepted at a target 0.01 below the full risk). VinDr's full risk (0.22–0.23) is below
  NIH validation's (0.245–0.264): the guarantee survives a shift to an easier site and fails towards a harder one.
  Which way a new site goes cannot be known without its labels.
- Calibrating on VinDr's own images certifies nothing with 200 or fewer, 0.5–36% of splits with 400, and 89–100%
  with 800 (27–36% of cases accepted); 3,200 images accept 53–62%. NIH needed about 200 patients (section 5).
- Label-shift weights are harmless here (violation 0) and raise coverage (tuned, target −0.01: 0.44 unweighted,
  0.53 BBSE, 0.56 oracle).
- At the NIH-chosen 20% deferral, 23–24% of VinDr images are deferred; accepted images are more accurate than
  deferred ones (0.79–0.80 vs 0.70–0.71).
- On VinDr our deferral score is again the worst (AURC: tuned 0.155 vs 0.104 for mean entropy, oracle 0.092; every
  other score better with intervals excluding 0, T29e).

**Pointing game on the radiologists' boxes (T30, F20).** 1,141 majority-positive image–finding pairs (up to 150 per
finding); a hit is a saliency peak inside any box of the readers who marked the finding; chance 0.069–0.070.
- The tuned ConvNeXt-T with Grad-CAM is best on VinDr too (0.593 [0.566, 0.622]; NIH 0.553).
- Grad-CAM stays poor for ViT-B/16 (0.164) and Integrated Gradients rescues it (0.493); DINOv2 attention rollout is
  again below chance (0.032).
- The CNN ranking flips between sites: for Stage A ConvNeXt-T, Grad-CAM led on NIH (0.511 vs 0.482) but Integrated
  Gradients leads on VinDr (0.547 vs 0.483, McNemar p = 0.0001); DINOv2 flips the same way (0.500 vs 0.420). On
  VinDr, Integrated Gradients beats Grad-CAM for 4 of 5 models. No single saliency method wins on both sites.

## What the paper can claim

1. Explanation quality comparisons must test more than one saliency method, with an occlusion control, on more
   than one site. Grad-CAM is unfaithful for ViTs and attention rollout is at or below chance on both NIH and
   VinDr boxes, while the best method for CNNs changes between the two sites.
2. Fusion gains need a capacity-matched control. Metadata explains about a third of the measured gain.
3. Higher input resolution trades robustness for accuracy. Confidence-based deferral does not detect acquisition
   shift: the threshold-margin score misses blur, and mean binary entropy, which ranks cases better in every
   condition, defers under 2% of cases under strong noise or blur (46% when clean) while AUROC drops by 0.10–0.14.
4. Risk-controlled deferral holds its guarantee on exchangeable data (worst violation 0.055 for δ = 0.1) and fails
   completely under the case-mix shift between the official NIH validation and test lists (violation 1.0). About 200
   labelled deployment patients restore a usable guarantee; reweighting for label shift does not. The choice of
   deferral score matters more: mean binary entropy accepts 82% of cases under the guarantee, our threshold-margin
   score 47%. With a fixed validation cut, entropy separates accepted from deferred cases more sharply (IU 0.84 vs
   0.53), but the share deferred swings from 7% (IU) to 50% (NIH test).
5. Whether a frozen foundation model beats fine-tuning depends on the number of labels. With all NIH labels the
   best uncontaminated probe (BiomedCLIP, 0.747) is 0.06 below a fine-tuned ConvNeXt-T; with 1% of the labels it
   is 0.062 above it. A 3B general VLM is at chance and ignores the lesion. Which frozen features are best depends on
   the site: on NIH the TorchXRayVision DenseNets are no better than ImageNet features, while on VinDr, a new site,
   the medical encoders pull ahead (RAD-DINO +0.151, BiomedCLIP +0.100, TorchXRayVision
   CheXpert +0.050 over ImageNet), except the MIMIC-supervised DenseNet (−0.057).
6. NIH-trained models transfer to VinDr-CXR without loss of AUROC (tuned ConvNeXt-T 0.904 vs 0.812 on the same
   findings, higher still with a unanimous reference), keep their ranking, and stay well below radiologists'
   operating points on 8 of 9 findings. External AUROC alone overstates readiness: calibration worsens (ECE 0.05).
   The apparent fall with patient age (0.92 under 40 to 0.86 at 60 and over, 7 findings) mostly reflects case mix:
   at a common distribution of co-existing findings the gap is 0.017 with overlapping intervals.
7. Encoder rankings survive a fair retraining of the weakest encoder: ResNet-50 given 10 epochs and a validated
   learning rate gains only +0.007 on NIH and +0.006 on VinDr and stays last.

Research code; not for clinical use.
