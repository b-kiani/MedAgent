# MedAgent-FM against published NIH ChestX-ray14 results

Scope: every comparison here uses the mean AUROC over the 14 ChestX-ray14 findings on the official NIH test list, the patient-wise split released with the dataset. Our numbers come from notebooks 01, 03 and 04 (tables T1, T2, T12, T14c, T14d). Published numbers were read from each paper's results tables. Tables: `results/literature/T25*.csv`. Figure: `results/literature/F14_published_vs_ours_official_split.png`.

## Where our classifiers stand

On the official split, published single models range from 0.745 to 0.830. The first ChestX-ray14 baseline reached 0.745 with ResNet-50 ([Wang 2017](https://doi.org/10.48550/arXiv.1705.02315)), and a multi-resolution model reached 0.761 ([Yao 2018](https://doi.org/10.48550/arXiv.1803.07703)). Results from 2019 to 2022 cluster between 0.806 and 0.822. That cluster includes a location-aware DenseNet at 0.807 ([Gündel 2019](https://doi.org/10.1007/978-3-030-13469-3_88)), cross-attention DenseNets at 0.817 ([Ma 2019](https://doi.org/10.1007/978-3-030-32226-7_81)), region-proposal saliency refinement at 0.821 ([Hermoza 2020](https://doi.org/10.1007/978-3-030-59725-2_52)), XProtoNet at 0.822 ([Kim 2021](https://doi.org/10.1109/cvpr46437.2021.01546)) and a Swin-L at 0.810 ([Taslimi 2022](https://doi.org/10.48550/arXiv.2206.04246)). The best verified single model is a ViT-B/16 pre-trained with MAE on 0.5 million chest X-rays, at 0.830 ([Xiao 2023](https://doi.org/10.1109/wacv56688.2023.00358)).

Our ConvNeXt-T sits inside that 2019–2022 cluster. One seed averages 0.813 at 224 px, and 0.816 with the tuned 320 px recipe. Our 3-seed ensembles reach 0.8215 [0.815–0.827] and 0.8257 [0.819–0.832]. The tuned ensemble is 0.004 below the MAE ViT-B. A single tuned model is 0.014 below it. This is competitive with ImageNet-initialised work, but it is not a new state of the art, and the paper should not claim one. Ensembling three seeds is not a method contribution. Its gain (+0.008) is about the size of the gaps between the published methods.

By finding, the tuned ensemble beats all four per-label columns of Baltruschat's Table 6 (Wang, Yao, Gündel, ResNet-38-large-meta) on 12 of 14 labels. Its largest margin is Pleural thickening (+0.035). The two exceptions are Infiltration (−0.003) and Hernia (−0.038 against ResNet-38-large-meta). Those comparators date from 2017–2019 and are single models, so this per-label view flatters an ensemble.

## A weakness this comparison exposes: our ResNet-50

Supervised ImageNet ResNet-50, fine-tuned on the official split, reaches 0.8170 ± 0.0015 over 10 runs ([Hosseinzadeh Taher 2021](https://doi.org/10.48550/arXiv.2108.05930)). Our ResNet-50 averages 0.776, which is 0.041 lower. XProtoNet's ResNet-50 also reaches 0.820. So the shared Stage-A recipe (224 px, fixed budget, one learning rate for all six encoders) under-trains ResNet-50. The six-encoder ranking in T1 therefore mixes architecture with recipe sensitivity. Only ConvNeXt-T was tuned (notebook 04). For the paper, either (a) report T1 as "one shared recipe" and add this published ResNet-50 number as a reference row, or (b) rerun ResNet-50 and DenseNet-121 with a per-encoder learning-rate search. Option (a) costs nothing. Option (b) costs about 1–2 GPU hours per encoder.

**Notebook 10 retrained it (T32).** All three Stage-A ResNet-50 runs had stopped at the 5-epoch limit, not by early
stopping. Two recipes were tried on seed 13 with up to 10 epochs and patience 3: AdamW 1e-4 (validation 0.804) and
AdamW 3e-4 (validation 0.820, stopped at epoch 8). The 3e-4 recipe, chosen on validation, was rerun on seeds 42 and
2026 (stopped at epochs 9 and 8). Single seeds now average 0.779 on the NIH test list (0.776 before) and the 3-seed
ensemble reaches 0.793 [0.785, 0.800] against 0.786: +0.007 [0.005, 0.009]. On VinDr the gain is +0.006 [0.001,
0.011] (0.847 vs 0.841). That is still 0.038 below the published 0.817, and still the weakest of the six encoders,
0.028 below ConvNeXt-T on NIH and 0.053 on VinDr. So longer training was not what held ResNet-50 back; the remaining
gap lies elsewhere in the recipe (image size, augmentation or initialisation were not varied). T1 should be reported
as one shared recipe, with the published ResNet-50 as a reference row.

## Split choice moves results more than most methods do

The same model scores very differently on the official split and on random patient-wise splits. Gündel's DNet drops from 0.841 on a random split to 0.807 on the official split, and its random splits vary with an SD of 0.019. Baltruschat's ResNet-50-large-meta drops from 0.822 (mean of 5 random re-samplings) to 0.795 ([Baltruschat 2019](https://doi.org/10.1038/s41598-019-42294-8)). REFERS reports 0.847 with all labels, on a split it describes as 70/10/20 ([Zhou 2022](https://doi.org/10.1038/s42256-021-00425-9)). The released test list holds about 23% of the images, so that split cannot be the released one. Results like these belong in T25c ("not comparable"), never beside ours.

## Metadata fusion agrees with Baltruschat, and a matched-capacity control splits the gain

Baltruschat found that adding age, sex and view position helped very little once the image network was trained end to end. Averaged over five random re-samplings, the gain was +0.003 for a fine-tuned ResNet-50 and +0.001 for networks trained from scratch. Only frozen off-the-shelf features gained more (+0.018). Over a frozen ConvNeXt-T we see a gain of the same order: +0.0035 [0.0019, 0.0054] for the cross-attention head (notebook 05, T18).

Notebook 05 adds a control that Baltruschat did not run. It trains the same head with every metadata field masked, so the head has the same capacity but no metadata. That control splits the +0.0035 in two:

- extra head capacity alone: +0.0023 [0.0010, 0.0037]
- metadata at matched capacity: +0.0012 [0.0003, 0.0023]

Both parts are significant after Holm correction. So about two thirds of the apparent fusion gain comes from the larger head and one third from the metadata. Notebook 03's quicker check, which masked metadata only at test time, had suggested that almost none of the gain came from the metadata. The trained control replaces that estimate. The paper should report fusion gains against a capacity-matched head, not against the image-only head.

## Zero-shot results against KAD

KAD, a knowledge-enhanced image–text model pre-trained on MIMIC-CXR, reaches 0.789 zero-shot on the official ChestX-ray14 test list at 224 px, and 0.802 at 1024 px ([Zhang 2023](https://doi.org/10.1038/s41467-023-40260-7)). In notebook 06 (T23), general CLIP ViT-B/16 is at chance (0.515), and BiomedCLIP reaches 0.644 on the NIH test list and 0.745 on the external IU set. So a biomedical image–text model gets part of the way without any NIH labels, but stays well below a model pre-trained on chest X-ray reports. RAD-DINO's model card lists all 112,120 NIH images among its self-supervised training data. Its NIH test-set probe results (T22) are therefore contaminated, though by images only, not labels, and the paper must flag this. With frozen features and a linear probe on all training labels (refitted in notebook 07), the best uncontaminated encoder, BiomedCLIP, reaches 0.747. That is about level with the first fine-tuned ChestX-ray14 baseline (0.745, [Wang 2017](https://doi.org/10.48550/arXiv.1705.02315)) and far below current fine-tuned models.

## External test on VinDr-CXR (notebooks 09 and 09b)

Most ChestX-ray14 papers in the table above report only the official NIH test list. Our models were also applied,
unchanged, to the 15,000 labelled VinDr-CXR images ([Nguyen 2022](https://doi.org/10.1038/s41597-022-01498-w) (not read in full);
two Vietnamese hospitals, 3 radiologists per image). On the 9 findings the two datasets share, the tuned ConvNeXt-T
reaches macro AUROC 0.904 [0.897, 0.911] on VinDr against 0.812 on NIH test, and the encoder ranking is the same on
both sets (docs/RESULTS.md, section 7). We did not check published NIH-to-VinDr numbers, so this is not placed in the
comparison table. RAD-DINO's released checkpoint was pretrained on MIMIC-CXR, CheXpert, NIH-CXR, PadChest and BRAX
(model card of [Pérez-García 2025](https://doi.org/10.1038/s42256-024-00965-w) (not read in full)); VinDr is outside
that set, and its frozen-feature lead over ImageNet features grows there (+0.151 vs +0.074 on NIH).
Notebook 09b adds the other frozen encoders. On VinDr the encoders pretrained on medical images all gain on ImageNet
features, by more than on NIH: BiomedCLIP +0.100 [0.086, 0.114] (NIH +0.025) and the CheXpert-supervised
TorchXRayVision DenseNet +0.050 [0.035, 0.065] (NIH −0.003, not significant). The MIMIC-supervised TorchXRayVision
DenseNet loses (−0.057) and general CLIP is level with ImageNet (−0.018). The best uncontaminated probe, BiomedCLIP
(0.801), is still 0.103 below the fine-tuned model.

## Notes on the sources

- Gündel 2019: Baltruschat states that Gündel also trained on PLCO images. Gündel's own Table 1 did not settle this when we read it, so the 0.807 row may include extra training data.
- Xiao 2023 cites Baltruschat's ResNet-50 at 0.806, but Baltruschat's own Table 6 gives 0.806 for ResNet-38-large-meta and 0.795 for ResNet-50-large-meta. We use the primary values.
- Wang 2017: the 14-finding official-split results are in the arXiv version (v5); the CVPR proceedings cover ChestX-ray8. The CVPR version is [Wang 2017](https://doi.org/10.1109/cvpr.2017.369).
- KAD's text gives 0.786 (95% CI 0.770–0.808) for the zero-shot result, while its Table 2 gives 0.789 for the same configuration.

Coverage: Except Baltruschat 2019 and Zhang 2023, whose full text came from PubMed Central, the papers came to me as an automatic summary of their full text, not the text itself. Check any exact number against the paper before you reuse it. Guan 2020 (0.816), Seyyed-Kalantari and MAE follow-ups such as LRFL appear in other papers' tables but were not read, so they are left out.
