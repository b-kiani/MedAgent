# Paper framing: an audit, not a new model

The experiments do not support a "new state of the art" paper. The tuned ConvNeXt-T is inside the published
range on NIH ChestX-ray14 (0.826 ensemble, 0.004 below the best verified model), and the agentic layer adds
deferral and explanations rather than accuracy. What the experiments do support is a set of checks that change
conclusions other papers draw from the same kind of pipeline. The paper should be written as that audit.

## Proposed title

**What changes when an explainable, self-deferring chest X-ray pipeline leaves its validation set: a two-site audit
of saliency, fusion, deferral guarantees and foundation models**

Shorter alternative: *Auditing the components of an agentic chest X-ray pipeline across NIH, IU and VinDr-CXR*.

## Target venues

Journals that publish evaluation and reproducibility work on medical imaging AI: *Medical Image Analysis*,
*IEEE Transactions on Medical Imaging*, *npj Digital Medicine*, *Radiology: Artificial Intelligence*. The audit
framing fits the last two best; MedIA and TMI will want the methods comparisons (saliency, deferral scores) at the
front.

## Abstract (draft; numbers from notebooks 01–10)

Pipelines that pair a chest X-ray classifier with explanations, metadata fusion and a quality-assurance agent that
defers uncertain cases are usually evaluated on one test split with one explanation method. We audited such a
pipeline, MedAgent-FM, on NIH ChestX-ray14 (official patient-wise split), Indiana University and VinDr-CXR (15,000
images, three radiologists each, never used for training or tuning). Six encoders were fine-tuned with three seeds
and seven frozen foundation models were probed. Five findings change how such pipelines should be reported. (1)
The ranking of encoders by explanation quality depends on the saliency method and on the site: Grad-CAM is
unfaithful for ViT-B (4% pass an occlusion control), attention rollout is below chance on both sites, and the best
method for CNNs flips between NIH and VinDr. (2) Two thirds of a metadata-fusion gain is head capacity, shown by a
capacity-matched control. (3) A finite-sample deferral guarantee (selective risk control) holds on exchangeable
data but fails completely under the case-mix shift between the official NIH validation and test lists; about 200
labelled deployment patients restore it, label-shift reweighting does not, and the choice of deferral score matters
more than the guarantee (mean binary entropy accepts 82% of cases, a threshold-margin score 47%). Yet no confidence
score detects acquisition shift: entropy, the better ranker in all 15 corruption conditions, defers under 2% of
strongly noised or blurred images, against 46% of clean ones. (4) Frozen foundation-model features beat fine-tuning
with 1% of the labels and lose with all of them, and which features are best changes with the site: three of four
medical-image encoders lead ImageNet features by 0.05–0.15 AUROC on VinDr, against at most 0.074 on NIH. (5) NIH-trained models score
higher on VinDr than on NIH (macro AUROC 0.904 vs 0.812 on nine shared findings) yet stay below radiologists'
operating points on 8 of 9 findings and are worse calibrated; their apparent decline with patient age shrinks from
0.063 to 0.017 once co-existing findings are balanced. External AUROC alone overstates readiness; we release the code
and the evaluation protocol.

## Claims and the evidence behind each

| # | Claim | Evidence | Status |
|---|---|---|---|
| 1 | Saliency comparisons need several methods, an occlusion control and more than one site | T17, T30; F10, F20 | done |
| 2 | Fusion gains need a capacity-matched control (metadata adds +0.0012 of +0.0035) | T18 | done |
| 3 | Higher resolution trades robustness for accuracy | T16, T19; F11 | done |
| 4 | Confidence-based deferral does not detect acquisition shift; entropy defers < 2% under strong noise or blur | T19, T19e; F11, F21 | done |
| 5 | Deferral guarantees fail under case-mix shift; ~200 deployment patients restore them; score choice dominates | T20, T20b, T27a–c, T29a–e; F12b, F16, F19 | done |
| 6 | Accepted cases are more accurate than deferred ones on external data; entropy separates them more but its deferral rate varies 7–50% across sites | T21, T21e, T29d | done |
| 7 | Probe vs fine-tune depends on label count; CXR-supervised features are weak | T22, T22a, T26; F13, F15 | done |
| 8 | Medical-image encoders gain on VinDr relative to ImageNet features (BiomedCLIP +0.100, XRV-CheXpert +0.050; XRV-MIMIC −0.057) | T28b, T28c from 09 and 09b; F17 | done |
| 9 | External AUROC is high, operating points are not; calibration worsens | T28a–e; F17, F18 | done |
| 10 | The age decline on VinDr is mostly case mix (gap 0.063 → 0.017 when reweighted) | T31, T31b; F22 | done |
| 11 | Encoder ranking holds with a properly retrained ResNet-50 (+0.007 NIH, +0.006 VinDr, still last) | T32 | done |

## What the paper must say plainly

- It is not a new state of the art on NIH ChestX-ray14.
- RAD-DINO's pretraining included NIH images (without labels), so its NIH numbers are optimistic; VinDr is outside
  its pretraining.
- MIMIC-CXR, CheXpert and MIMIC-IV were not used: their agreements forbid online platforms. The MIMIC Stage B
  protocol (`docs/MIMIC_STAGE_B.md`) is ready for institutional compute.
- VinDr labels come from three readers per image, NIH labels from report mining; finding definitions differ, so the
  VinDr gain cannot be attributed to label quality alone.
- The QA agent's original deferral score was the worst of five tested; the paper reports the entropy score as the
  agent's score and the margin score as an ablation, and states that neither detects degraded images, so a
  deployed agent needs a separate image-quality check.
- ResNet-50 stays 0.038 below the best published ResNet-50 on the official split even after retraining; T1 is one
  shared recipe, not a tuned comparison of architectures.
- The "agentic" layer is a rule-based orchestration of classifier, saliency, fusion and deferral, plus a small
  general VLM tested for evidence use. The 3B VLM was at chance and ignored the lesion region.

Research code; not for clinical use.
