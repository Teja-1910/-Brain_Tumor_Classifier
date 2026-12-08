# Task 1: Dataset analysis and baseline (base-paper pipeline)

**Project:** Enhanced Multiclass Brain Tumor Classification Using Deep Learning with Improved Class Balancing
(Mohan Babu University, batch A6-14)
**Notebook:** `notebooks/01_baseline.ipynb` · **Outputs:** `results/`

## 1. Dataset

| | |
|---|---|
| Name | Brain Tumor MRI Dataset for Deep Learning |
| Source | https://www.kaggle.com/datasets/alamshihab075/brain-tumor-mri-dataset-for-deep-learning |
| Content | 2-D MRI slices (JPEG), axial, sagittal and coronal views, T1/T2-weighted |
| Classes | glioma, meningioma, no tumor, pituitary |
| Images downloaded | **9,257** |
| Images after cleaning | **7,827** |

### Images per class

| Class | Downloaded | After cleaning | % of cleaned |
|---|---|---|---|
| Glioma | 3,293 | 3,155 | 40.3 % |
| Meningioma | 3,593 | 3,057 | 39.1 % |
| Pituitary | 1,560 | 1,021 | 13.0 % |
| No tumor | 811 | 594 | 7.6 % |
| **Total** | **9,257** | **7,827** | 100 % |

The dataset is **imbalanced**: the largest class (glioma) has **5.3×** more images than the smallest (no tumor).
A model trained on it sees the rare classes far less often, which is the problem the project's class-balancing methods address.
Bar chart: `results/figures/dataset_class_distribution.png`. Sample images (5 per class): `results/figures/dataset_samples.png`.

### Data cleaning
The download is not clean, so before splitting we:

| Step | Images |
|---|---|
| Files found | 9,257 |
| Exact duplicate files removed (identical MD5 hash) | −1,336 |
| Near-identical copies with **different** labels removed (label noise) | −94 |
| **Kept** | **7,827** |

The remaining near-identical copies of a scan (difference-hash ≤ 2 bits; 740 images in 261 groups) are kept **together in one split**,
so the same scan can never appear in both training and test. This prevents an inflated test score (data leakage).
*Limitation:* the dataset has no patient IDs, so different slices of the same patient may still fall into different splits.

## 2. Preprocessing (base paper: Pilaoon et al., IEEE 2025)

1. **Morphological skull / artifact removal:** Otsu threshold → opening (removes text labels and small artifacts) → erosion (detaches the
   skull) → largest connected component (the brain) → convex hull → mask and crop to the brain. If the brain region found is implausibly
   small (failed segmentation, mostly sagittal/coronal slices), the whole head is kept so no tumour tissue is lost.
2. **CLAHE** (clip limit 2.0, 8×8 tiles) to enhance local contrast, then padding to a square.
3. **Augmentation** (training only): horizontal flip, ±15° rotation, ±10 % zoom, ±5 % shift, brightness/contrast.

Before/after grid (original → skull removed → CLAHE): `results/figures/preprocessing_base_paper.png`. Code: `src/preprocessing.py`.

## 3. Fixed data split: stratified 70 / 15 / 15, seed 42

| Class | Train | Val | Test | Train (balanced) |
|---|---|---|---|---|
| Glioma | 2,203 | 475 | 477 | 419 |
| Meningioma | 2,145 | 459 | 453 | 419 |
| No tumor | 419 | 95 | 80 | 419 |
| Pituitary | 712 | 145 | 164 | 419 |
| **Total** | **5,479 (70 %)** | **1,174 (15 %)** | **1,174 (15 %)** | **1,676** |

Files: `train.csv`, `val.csv`, `test.csv` (and `train_balanced.csv`, the training set undersampled to its smallest class) in
`data/splits/` and `results/splits/`. Every experiment in the project uses exactly these images.

## 4. Baseline model: InceptionV3

ImageNet-pretrained InceptionV3 (299×299), fine-tuned with AdamW (lr 2e-4), warm-up + cosine schedule, mixed precision, batch 32,
up to 25 epochs; the model with the best validation macro-F1 is kept (early stopping, patience 6) and evaluated once on the test set.

Test set: **1,174 images** (macro averages over the 4 classes; recall = sensitivity).

| Training set | Accuracy | Precision | Recall | Specificity | F1 (macro) | AUC | Epochs |
|---|---|---|---|---|---|---|---|
| **Imbalanced** (5,479 images) | **99.49 %** | 99.39 % | 99.06 % | 99.82 % | **0.9922** | 0.9991 | 25 |
| Balanced, undersampled (1,676 images) | 96.76 % | 95.93 % | 96.83 % | 98.81 % | 0.9637 | 0.9969 | 16 (early stop) |

**Per class, imbalanced training set**

| Class | Precision | Recall | F1 | AUC | Test images |
|---|---|---|---|---|---|
| Glioma | 0.9958 | 0.9979 | 0.9969 | 0.9992 | 477 |
| Meningioma | 0.9978 | 0.9956 | 0.9967 | 0.9981 | 453 |
| No tumor | 1.0000 | 0.9750 | 0.9873 | 0.9999 | 80 |
| Pituitary | 0.9819 | 0.9939 | 0.9879 | 0.9994 | 164 |

**Per class, balanced training set**

| Class | Precision | Recall | F1 | AUC | Test images |
|---|---|---|---|---|---|
| Glioma | 0.9771 | 0.9832 | 0.9801 | 0.9980 | 477 |
| Meningioma | 0.9685 | 0.9514 | 0.9599 | 0.9930 | 453 |
| No tumor | 0.9398 | 0.9750 | 0.9571 | 0.9995 | 80 |
| Pituitary | 0.9518 | 0.9634 | 0.9576 | 0.9971 | 164 |

**Observations**
* The base-paper pipeline transfers well to 4 classes: 99.49 % accuracy, macro-F1 0.992 (the paper reports 99.73 % on its
  easier *binary* glioma task).
* Balancing by **undersampling hurts** (−2.7 points accuracy, −2.9 points F1): it throws away 69 % of the training images
  (5,479 → 1,676), and meningioma recall drops most (99.6 % → 95.1 %). This motivates our balancing methods, which handle the
  imbalance **without discarding data** (class weights, focal loss, weighted sampling, SMOTE, Mixup).
* The rarest class (no tumor, 80 test images) has the lowest recall on the imbalanced set (97.5 %, 2 of 80 missed): the
  class our balancing methods should improve.

Confusion matrices, loss/accuracy curves and ROC curves: `results/figures/baseline_*.png`.
Trained models: `results/checkpoints/baseline_inceptionv3_base_paper_{imbalanced,balanced}.pth`.
Training time on Kaggle (2 × T4, both runs in parallel): 16 min.

## 5. Summary

Baseline done. InceptionV3 with the base paper's pipeline (morphological skull removal + CLAHE + augmentation) gives
**99.49 % accuracy** (macro-F1 0.992, AUC 0.999) on the 4-class test set of 1,174 images when trained on the imbalanced
training set, and 96.76 % (macro-F1 0.964) when trained on the balanced, undersampled set. Next: our new morphology and
enhancement methods.
