# Proposed methods: preliminary experiments (base paper vs ours)

**Notebook:** `notebooks/02_proposed_methods.ipynb` · **Outputs:** `results/` · same fixed 70/15/15 split, same base-paper
preprocessing and the same 1,174-image test set as the baseline (`docs/01_baseline_report.md`).

| Component | Preliminary experiments (this report) | Planned extension |
|---|---|---|
| 1. Morphological ops | base skull removal vs our top-hat/black-hat and gradient: before/after images | all ops compared by accuracy |
| 2. Enhancement | CLAHE vs our gamma + CLAHE and unsharp masking + CLAHE: images + image-quality measures | full metric comparison |
| 3. Augmentation vs statistical | augmentation only vs **class-weighted loss** (InceptionV3, imbalanced set) | focal loss, SMOTE, Mixup … |
| 4. New models | InceptionV3 vs **ConvNeXt V2-Tiny**, short training, imbalanced and balanced | DINOv3, full training |

## How to read small differences
The baseline was trained twice with identical settings (notebook 01 and again inside notebook 02). On the imbalanced set it
scored **99.49 %** and **99.15 %** accuracy (macro-F1 0.9922 and 0.9892): GPU training is not bit-exact, so **differences
below about 0.5 points are within run-to-run noise** and are not reported as improvements. In the tables below, "Base (run 2)"
is the baseline trained in the same session as our methods; "Base (run 1)" is the official baseline from notebook 01.

## 1. Morphological operations (images)
The base paper uses morphology only to remove the skull. We add morphology *inside* the brain, before CLAHE:
* **Top-hat / black-hat** (`image + top-hat − black-hat`, ~17 px ellipse at 512 px): boosts small bright details (lesions) and
  darkens small dark details: stronger local contrast, visibly more texture.
* **Morphological gradient** (`image + 0.5 × (dilation − erosion)`): adds edge energy, sharpening tumour and tissue boundaries.

Figures: `results/figures/morphology_operations.png` (what each operation does on one glioma) and
`results/figures/morphology_before_after.png` (original / base / ours, one image per class).

## 2. Enhancement: CLAHE vs ours (images + quality measures)
Mean over 200 test images (50 per class), brain region only:

| Method | RMS contrast | Sharpness (Laplacian variance) | Entropy (bits) |
|---|---|---|---|
| No enhancement (skull removed only) | 0.110 | 264 | 6.37 |
| **Base: CLAHE** | 0.218 | 425 | 6.25 |
| Ours: gamma (γ = 0.8) + CLAHE | **0.234** | 444 | 6.25 |
| Ours: unsharp masking + CLAHE | 0.232 | **992** | **6.36** |

* CLAHE doubles the contrast of the raw brain image (0.110 → 0.218).
* **Gamma + CLAHE** gives the highest contrast (+7 % over CLAHE): dark tumour cores and oedema become brighter.
* **Unsharp masking + CLAHE** more than doubles sharpness (+134 % over CLAHE) and keeps the most information (entropy).
* Higher image-quality numbers do not automatically mean higher classification accuracy: that is tested in the next experiments.

Figures: `results/figures/enhancement_before_after.png`, `results/figures/enhancement_image_quality.png`.

## 3. Augmentation only vs class-weighted loss (InceptionV3, imbalanced training set)
Class weights (inverse frequency): glioma 0.62, meningioma 0.64, no tumor 3.27, pituitary 1.92: a missed *no tumor* image
costs about 5× more than a missed glioma.

| Method | Accuracy | Precision | Recall | F1 (macro) | AUC | Recall: no tumor |
|---|---|---|---|---|---|---|
| Base: augmentation only (run 1) | 99.49 % | 99.39 % | 99.06 % | 0.9922 | 0.9991 | 97.5 % |
| Base: augmentation only (run 2) | 99.15 % | 98.91 % | 98.94 % | 0.9892 | 0.9984 | 97.5 % |
| **Ours: + class-weighted loss** | 99.40 % | 99.33 % | 99.01 % | 0.9916 | **0.9992** | 97.5 % |

**Finding:** class weights perform **on par** with the baseline (between the two baseline runs; no change in no-tumor recall,
78/80 in all three runs). With the baseline already at ~99 %, the 5.3 : 1 imbalance costs little when the model is trained on
all images; the clear loss comes from **undersampling** (96.76 %, see the baseline report). The next experiments test stronger methods (focal loss,
weighted sampling, SMOTE, Mixup) and repeats runs to separate real gains from noise.

## 4. New model: ConvNeXt V2-Tiny vs InceptionV3
ConvNeXt V2-Tiny (2023, ImageNet-22k pretrained, 224 px, 27.9 M parameters), **short training**: max 10 epochs, AdamW lr 1e-4.
InceptionV3 (base paper, 21.8 M parameters): up to 25 epochs.

| Training set | Model | Accuracy | F1 (macro) | AUC | Epochs | Train min |
|---|---|---|---|---|---|---|
| Imbalanced | Base: InceptionV3 (run 1) | **99.49 %** | **0.9922** | 0.9991 | 25 | 15.4 |
| Imbalanced | Base: InceptionV3 (run 2) | 99.15 % | 0.9892 | 0.9984 | 21 | 13.8 |
| Imbalanced | **Ours: ConvNeXt V2-Tiny** | 98.98 % | 0.9880 | 0.9989 | 10 | 10.2 |
| Balanced | Base: InceptionV3 (run 1) | 96.76 % | 0.9637 | 0.9969 | 16 | 5.2 |
| Balanced | Base: InceptionV3 (run 2) | 96.00 % | 0.9619 | 0.9972 | 25 | 6.0 |
| Balanced | **Ours: ConvNeXt V2-Tiny** | **97.02 %** | **0.9655** | **0.9982** | 10 | 3.5 |

**Findings:**
* On the **balanced (small) training set** ConvNeXt V2 is the **best model** on every metric, with 40 % of the epochs and the
  shortest training time (3.5 min): the modern, ImageNet-22k-pretrained model learns more from little data.
* On the **imbalanced (full) set** it comes within 0.2–0.5 points of InceptionV3 after only 10 epochs. Validation accuracy
  had levelled off by epoch 7 (98.7 %), so the next experiments tune the recipe (higher resolution, stronger regularisation)
  rather than just training longer.

Figures: `results/figures/training_comparison.png`, `results/figures/models_convnextv2_tiny_*` and
`results/figures/balancing_inceptionv3_*` (confusion matrices, training curves).

## Summary
Preliminary results. Morphology and enhancement: our top-hat/black-hat, gradient, gamma and unsharp-masking pipelines are
implemented and compared visually; unsharp + CLAHE doubles sharpness and gamma + CLAHE gives the highest contrast versus the
base paper's CLAHE. Class-weighted loss matches the base paper's augmentation (99.40 % vs 99.15–99.49 %). ConvNeXt V2 beats
InceptionV3 on the balanced set (97.02 % vs 96.00–96.76 %, AUC 0.998) and is close on the full set with short training.
Next: accuracy for every method, focal loss / SMOTE / Mixup, DINOv3 as the second new model, full training, repeated runs).
