# Enhanced Multiclass Brain Tumor Classification Using Deep Learning with Improved Class Balancing

Capstone project, Mohan Babu University, batch **A6-14**.

**Base paper:** Pilaoon et al., IEEE 2025. Binary glioma classification with morphological skull/artifact
removal + CLAHE + augmentation; InceptionV3 was best (99.73 %).
**This project:** extends it to **4 classes** (glioma, meningioma, no tumor, pituitary), improves every stage and
compares each one against the base paper.

| # | Stage | Base paper | Ours |
|---|---|---|---|
| 1 | Morphological ops | skull / artifact removal | opening/closing, top-hat/black-hat, gradient |
| 2 | Enhancement | CLAHE | gamma, unsharp masking, bilateral/NLM denoise + CLAHE |
| 3 | Class balancing | augmentation | class weights, weighted sampler, focal loss, SMOTE on CNN features, Mixup/CutMix |
| 4 | Augmentation | flip, rotation, zoom, shift, brightness | RandAugment, TrivialAugment, AugMix, CutMix/Mixup compared; **random erasing** kept |
| 5 | Models | InceptionV3 | ConvNeXt V2, DINOv3, EfficientNetV2-S compared; **ConvNeXt V2 (384 px)** best |

## Final result (same fixed split, same 1,174 test images)
**Final model:** ConvNeXt V2-Tiny at 384 px (ImageNet-22k pretrained), skull removal + unsharp masking + CLAHE,
classical augmentation + random erasing, class-weighted loss (imbalanced set), EMA weights, label smoothing, stochastic
depth, test-time flip; 3 networks trained with different seeds and averaged (deep ensemble). The model choice was made
on the **validation** set (notebook 06, Part C); the test set was used once.

| Metric | Imbalanced: base paper | **Imbalanced: ours** | Balanced: base paper | **Balanced: ours** |
|---|---|---|---|---|
| Accuracy | 99.49 % | **99.57 %** | 96.76 % | **97.61 %** |
| Precision (macro) | 99.39 % | **99.53 %** | 95.93 % | **97.48 %** |
| Recall / sensitivity (macro) | 99.06 % | **99.37 %** | 96.83 % | **98.14 %** |
| Specificity (macro) | 99.82 % | **99.85 %** | 98.81 % | **99.11 %** |
| F1 (macro) | 99.22 % | **99.45 %** | 96.37 % | **97.80 %** |
| AUC (macro, one-vs-rest) | 0.9991 | 0.9990 | 0.9969 | **0.9993** |
| Wrong test images | 6 | **5** | 38 | **28** |

**One network vs one network (mean of 3 seeds):** InceptionV3 99.01 % / 96.39 %; ConvNeXt V2 **99.37 % / 97.50 %**
(imbalanced / balanced). The gain is not due to the averaging alone.

### What each part contributes (ablation study, notebook 06)
One thing is changed at a time, everything else kept equal (test accuracy, imbalanced / balanced training set).

| Part | Change | Result |
|---|---|---|
| Morphology (InceptionV3) | + opening/closing, top-hat/black-hat, gradient, all three | no gain over the base paper's skull removal (best: top-hat/black-hat 99.32 % / 96.51 % vs 99.49 % / 96.76 %) |
| Enhancement (InceptionV3) | gamma, unsharp, bilateral, NLM (each + CLAHE) | gamma + CLAHE 99.49 % with higher macro-F1 (0.9945 vs 0.9922); bilateral + CLAHE **97.53 %** on the balanced set (+0.77 pts) |
| Augmentation (ConvNeXt V2, 3 seeds) | random erasing on vs off | macro-F1 +0.13 / +0.14 pts, accuracy +0.05 / 0.00 pts |
| Model (chosen on validation) | ConvNeXt V2 / DINOv3 mix | ConvNeXt V2 alone (weight 1.0 on both sets) = the final model |

The largest gain comes from the model and its training recipe; enhancement and random erasing add smaller gains, and
extra morphology is not needed. Details: `docs/base_vs_ours.md`, `docs/06_ablation_study_report.md`.

Every experiment is run on the **imbalanced** and the **balanced** training set and evaluated on the same
held-out test set: accuracy, precision, recall (sensitivity), specificity, macro-F1, AUC, confusion matrix, then charts +
Grad-CAM, then predictions on unseen images (Gradio demo).

## Dataset
[Brain Tumor MRI Dataset for Deep Learning](https://www.kaggle.com/datasets/alamshihab075/brain-tumor-mri-dataset-for-deep-learning)
(Kaggle, MIT licence): 9,257 JPEG files in `Train/` and `test/` folders, 4 classes.

| class | downloaded | after cleaning |
|---|---|---|
| glioma | 3,293 | 3,155 |
| meningioma | 3,593 | 3,057 |
| no tumor | 811 | 594 |
| pituitary | 1,560 | 1,021 |
| **total** | **9,257** | **7,827** |

Imbalance after cleaning: **5.3 : 1** (glioma vs no tumor).

### Data cleaning (important)
The raw dataset is **not clean**: 1,336 files are exact duplicates (MD5), and many scans appear again as near-identical
re-encoded copies, some of them in both the train and test folders. `src/data.py` therefore:
1. drops exact duplicates (−1,336),
2. links near-identical images (difference-hash ≤ 2 bits) into groups, and drops groups whose copies carry
   **different labels** (−94, label noise),
3. splits by **group**, so the same scan can never be in both train and test.

The dataset has no patient IDs, so neighbouring slices of the same patient can still end up in different splits.
Report this as a limitation.

### Fixed split: stratified 70 / 15 / 15, seed 42 (`data/splits/*.csv`, committed: never regenerate)

| class | train | val | test | train (balanced) |
|---|---|---|---|---|
| glioma | 2,203 | 475 | 477 | 419 |
| meningioma | 2,145 | 459 | 453 | 419 |
| no tumor | 419 | 95 | 80 | 419 |
| pituitary | 712 | 145 | 164 | 419 |
| **total** | **5,479** | **1,174** | **1,174** | **1,676** |

* `train.csv` = imbalanced training set; `train_balanced.csv` = it undersampled to the smallest class; val/test are shared
* images are identified by MD5, so the CSVs work on any machine

## Project layout
```
data/splits/                  the fixed split: train.csv, train_balanced.csv, val.csv, test.csv (committed)
notebooks/
  01_baseline.ipynb               dataset analysis, cleaning, fixed split, base-paper preprocessing, InceptionV3 baseline
  02_preprocessing_methods.ipynb  every morphology and enhancement method: images, image quality, ROC curves
  03_class_balancing.ipynb        augmentation (base paper) vs Mixup/CutMix, class weights, focal loss, sampler, SMOTE
  04_augmentation_study.ipynb     advanced augmentation (RandAugment, TrivialAugment, AugMix, CutMix/Mixup) vs classical
  05_final_method.ipynb           final networks (ConvNeXt V2 384 px, DINOv3) vs the base paper, 3 seeds
  06_ablation_study.ipynb         accuracy of every preprocessing method; random erasing on/off; final model selection
results/                      figures/, tables/, metrics/, splits/, results.csv; checkpoints/*.pth (git-ignored)
src/
  config.py                   classes, paths, dataset auto-location (local / Kaggle / Colab)
  data.py                     discovery, de-duplication, fixed split, Dataset, augmentation
  preprocessing.py            pipelines: base_paper, our morphology and enhancement pipelines
  models.py                   timm models: InceptionV3, ConvNeXt V2, DINOv3, EfficientNetV2-S
  ensemble.py                 final model: seed averaging + model weights chosen on validation
  train.py                    AdamW + warmup/cosine, AMP, early stopping on val macro-F1, class-weighted loss
  evaluate.py                 metrics incl. specificity & AUC, confusion matrix / ROC / curves, results log
  experiment.py               one training run; runs several in parallel on 2 GPUs
  inference.py                load a trained checkpoint, predict a new MRI, Grad-CAM heatmap
app.py                        live demo (Gradio): upload an MRI -> prediction + Grad-CAM
examples/                     8 test MRIs (2 per class) for the demo
scripts/download_models.py    fetches the trained models (*.pth) from the GitHub Release
docs/                         base_vs_ours.md comparison table, reports
```

## How to run
**Kaggle (recommended, free GPU):** *Create → New Notebook → File → Import Notebook* → upload a notebook from
`notebooks/` → *Settings*: Accelerator **GPU T4 x2**, Internet **on** → *Save Version → Save & Run All*.
The first cell clones this repo; the dataset downloads automatically (or attach it with *Add Input*).
Check that the configuration cell prints `device=cuda`. Download `results/` from the version's *Output*.

**Colab:** open the notebook from GitHub, *Runtime → GPU*, *Run All*.

**Local:** `pip install -r requirements.txt`, then `jupyter lab notebooks/`. Set `SMOKE_TEST=1` for a quick CPU
check that everything runs (writes to `results_smoke/`, never to `results/`).

**Demo (any laptop, no GPU):** step-by-step guide in `docs/Laptop_Setup_Guide.pdf`.
```
python scripts/download_models.py   # trained models from the GitHub Release -> results/checkpoints/
python app.py                       # opens http://127.0.0.1:7860: upload an MRI -> class + confidence + Grad-CAM
```
_Research demo for a student project, not a medical device._

## Status
- [x] 01 Baseline reproduced (InceptionV3)
- [x] 02 Morphology and enhancement methods
- [x] 03 Class balancing methods
- [x] 04 Advanced augmentation study
- [x] 05 Final method: beats the base paper on both training sets
- [x] 06 Ablation study: accuracy of every preprocessing method, random erasing on/off, final model selection
- [x] Grad-CAM + Gradio demo
