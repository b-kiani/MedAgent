# Stage B on MIMIC — image + report indication + EHR fusion (run on your own GPU)

This is the multimodal experiment of the paper. It needs PhysioNet credentialed data, so it runs **only on
your own or your institution's machine**. The script refuses to start on Kaggle or Colab. Do not copy
MIMIC files, caches or extracted features to any online service. The aggregate results it writes (tables,
figures) can normally be shared; check your data use agreement.

## 1. What you need

| Item | Where it comes from | Used for |
|---|---|---|
| MIMIC-CXR-JPG (v2.0.0 or v2.1.0) | physionet.org/content/mimic-cxr-jpg | images, `mimic-cxr-2.0.0-metadata/chexpert/split.csv.gz` |
| MIMIC-CXR reports | physionet.org/content/mimic-cxr, file `mimic-cxr-reports.zip` | the INDICATION / HISTORY text only |
| MIMIC-IV (v2.2 or later) | physionet.org/content/mimiciv, `hosp/` module | `patients`, `labevents`, `d_labitems` |
| GPU | ≥ 12 GB memory (16–24 GB recommended) | backbone training |
| Disk | ~ 600 GB for MIMIC-CXR-JPG + ~ 15 GB for the cache and features under `--work` | |
| Python | 3.10+, PyTorch with CUDA, `timm`, `transformers`, `scikit-learn`, `pandas`, `pillow`, `matplotlib`, `scipy` | |

Your PhysioNet account must hold the credentialed access and the signed data use agreement for all three
projects. MIMIC-CXR and MIMIC-IV share each patient's date shift, which is what lets lab values be matched
to the time of each X-ray.

## 2. Run

```bash
unzip MedAgent-FM-repo.zip && cd medagent-fm
pip install -r requirements.txt

# 10-minute smoke test on 600 images (checks paths and the GPU; numbers are meaningless)
python scripts/run_mimic_stage_b.py \
    --mimic-cxr-jpg /data/physionet/mimic-cxr-jpg/2.1.0 \
    --reports /data/physionet/mimic-cxr/2.1.0/mimic-cxr-reports.zip \
    --mimic-iv /data/physionet/mimiciv/3.1 \
    --work /data/medagent_work_smoke --out results_mimic_smoke --max-images 600 --epochs 1 --seeds 13

# full run
python scripts/run_mimic_stage_b.py \
    --mimic-cxr-jpg /data/physionet/mimic-cxr-jpg/2.1.0 \
    --reports /data/physionet/mimic-cxr/2.1.0/mimic-cxr-reports.zip \
    --mimic-iv /data/physionet/mimiciv/3.1 \
    --work /data/medagent_work --out results_mimic
```

To reuse the best setting found by the Kaggle hyperparameter search (notebook 04), add
`--hp-json path/to/summary_hpo.json`. Every step is cached in `--work`; if the run stops, run the same
command again and it continues where it stopped.

Rough timings on one RTX 3090/4090-class GPU: image cache 30–90 min (CPU-bound), each backbone
(5 epochs, ~240k frontal images) 1–2 h, report parsing 5–10 min, lab extraction 20–40 min (labevents is
read in chunks), text embedding 10 min, fusion heads 30–60 min, analysis 10 min. About 6–10 h in total for 3
seeds; `--seeds 13` runs one seed in roughly a third of that time.

## 3. What it does (and the two leakage rules)

1. **Cohort.** Frontal images (PA/AP), official MIMIC-CXR split, 14 CheXpert labels (uncertain → negative).
2. **Images.** convnext-tiny trained on the training split per seed, with the same recipe as Stage A; its
   pooled features and logits are saved for every image.
3. **Text: indication only.** CheXpert labels are extracted from the report's FINDINGS and IMPRESSION, so
   those sections are never used. Only INDICATION / HISTORY / REASON FOR EXAM (written when the exam was
   ordered) is embedded with a frozen CXR-BERT (falls back to Bio_ClinicalBERT if CXR-BERT's custom code does
   not load; `--text-model hashing` gives a download-free bag-of-words baseline). The ordering clinician's
   suspicion ("eval for pneumonia") is legitimate pre-test information and is expected to help.
4. **EHR: before the image only.** Age and sex at the study, and the last value of creatinine, WBC,
   hemoglobin, lactate, sodium, potassium, platelets and urea nitrogen measured in the 48 h *before* the X-ray
   (`--lab-window-h`). Values after the image are never used.
5. **Fusion.** Heads on frozen features: image only, text only, EHR only, image+text, image+EHR, and all four
   inputs with concat / gated / cross-attention / hierarchical fusion × modality dropout 0 / 0.25 / 0.5;
   leave-one-modality-out for the configuration that is best on validation. 3 seeds each.
6. **Analysis.** Official test split; patient-level paired bootstrap of macro-AUROC against image only,
   Holm across configurations; the same with text, labs or every non-image input missing at test.

## 4. Outputs (in `--out`)

- `tables/M2_fusion_summary.csv` — one row per configuration: seed-mean and ensemble AUROC with 95% CI,
  difference vs image only with CI and Holm flag, robustness columns (`no_text_…`, `no_labs_…`,
  `image_only_inputs_…`), mean gate weights for gated fusion.
- `tables/M1_fusion_runs.csv` — every head run (validation AUROC, epochs).
- `figures/M_fusion_vs_image_only.png` — differences vs image only, with all inputs, without text, and with
  only the image.
- `summary_mimic_stage_b.json` — cohort sizes, lab coverage and item IDs used, backbone metrics.

To share results back, send `results_mimic/` only (no `--work` folder: it holds image caches and features
derived from MIMIC).
