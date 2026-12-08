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
| 4 | Models | InceptionV3 | ConvNeXt V2, DINOv3, (optional) Swin V2 |

Every experiment is run on the **imbalanced** and the **balanced** training set and evaluated on the same
held-out test set: accuracy, precision, sensitivity, specificity, macro-F1, AUC, confusion matrix, then charts +
Grad-CAM, then predictions on unseen images (Gradio demo).

## Dataset
[Brain Tumor MRI Dataset for Deep Learning](https://www.kaggle.com/datasets/alamshihab075/brain-tumor-mri-dataset-for-deep-learning)
(Kaggle, MIT licence): 9,257 files, `Train/Train/<Class>/images/*.jpg` and `test/test/<Class>/images/*.jpg`.

### Data cleaning (important)
The raw dataset is **not clean**: only 7,921 of the 9,257 files are unique, and **213 test images also appear
in the training folder** (plus 166 near-identical re-encoded copies). Training on them leaks the test set and
inflates accuracy. `src/data.py` therefore:

| Step | Images |
|---|---|
| Files found | 9,257 |
| Exact duplicates removed (MD5) | −1,123 |
| Train images identical to a test image removed | −213 |
| Train images near-identical to a test image removed (difference-hash ≤ 2 bits, checked visually) | −166 |
| **Kept** | **7,755** |

About 6 % of the duplicated train/test pairs had **different labels** in the two folders, so the dataset also has some label noise.
The dataset has no patient IDs, so neighbouring slices of the same patient can still end up in both train and test.
Report this as a limitation.

### Fixed split (`data/splits/*.csv`, committed: never regenerate)

| class | train (imbalanced) | train (balanced) | val | test |
|---|---|---|---|---|
| glioma | 2,580 | 345 | 456 | 136 |
| meningioma | 2,504 | 345 | 442 | 134 |
| no tumor | 345 | 345 | 61 | 93 |
| pituitary | 738 | 345 | 130 | 136 |
| **total** | **6,167** | **1,380** | **1,089** | **499** |

* test = official `test` folder (de-duplicated); val = stratified 15 % of the cleaned train folder (seed 42)
* balanced = imbalanced train undersampled to the smallest class; val/test are the same for both variants
* images are identified by MD5, so the CSVs work on any machine

### Base-paper preprocessing (skull/artifact removal + CLAHE)
![base-paper preprocessing](docs/figures/preprocessing_base_paper.png)

## Project layout
```
src/
  config.py          classes, paths, dataset auto-location (local / Kaggle / Colab)
  data.py            discovery, de-duplication, fixed split, Dataset, augmentation
  preprocessing.py   pipelines registry: "none", "base_paper" (ours are added here)
  models.py          timm model zoo: InceptionV3, ConvNeXt V2, DINOv3, Swin V2
  train.py           AdamW + warmup/cosine, AMP, early stopping on val macro-F1
  evaluate.py        metrics incl. specificity & AUC, confusion matrix / ROC / curves, results log
notebooks/
  01_baseline_inceptionv3.ipynb   split + base-paper pipeline + InceptionV3 (imbalanced & balanced)
scripts/build_notebooks.py        regenerates the notebooks
data/splits/                      the fixed split (committed)
outputs/                          figures/, results/results.csv (all experiments), checkpoints/ (git-ignored)
docs/base_vs_ours.md              comparison tracker for the guide
```

## How to run
**Kaggle (recommended, free GPU):** New Notebook → *File → Import Notebook* → upload
`notebooks/01_baseline_inceptionv3.ipynb` → *Add Input* → the dataset above → *Settings*: GPU, Internet **on** →
*Run All*. The first cell clones this repo automatically. Outputs land in `/kaggle/working/outputs`. Download
`outputs/results/` and `outputs/figures/` and commit them.

**Colab:** open the notebook from GitHub, *Runtime → GPU*, *Run All* (dataset downloads through `kagglehub`).

**Local:** `pip install -r requirements.txt`, then `jupyter lab notebooks/`. Set `SMOKE_TEST=1` for a 1-minute CPU
check that everything runs.

Expected time on a Kaggle P100/T4: ~30–45 min for both InceptionV3 runs.

## Roadmap
- [x] Project structure, cleaning, fixed split, base-paper preprocessing, InceptionV3 baseline notebook
- [ ] 02 Morphology (Task 1)  - [ ] 03 Enhancement (Task 2)  - [ ] 04 Class balancing (Task 3)
- [ ] 05 Models (Task 4)  - [ ] 06 Grad-CAM + unseen-image prediction + Gradio demo
