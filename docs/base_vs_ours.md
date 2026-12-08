# Base paper vs ours: comparison tracker

Every row is filled from `results/results.csv` (test set of the fixed 70/15/15 split, 1,174 images, macro-averaged).
The same split and test set are used for all rows.

## 0. Baseline: base-paper pipeline on 4 classes (InceptionV3)
| Train set | Train images | Accuracy | Precision | Recall | Specificity | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| Imbalanced | 5,479 | 0.9949 | 0.9939 | 0.9906 | 0.9982 | 0.9922 | 0.9991 |
| Balanced (undersampled) | 1,676 | 0.9676 | 0.9593 | 0.9683 | 0.9881 | 0.9637 | 0.9969 |

## 1. Morphological operations
| Method | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Base: skull/artifact removal | (= baseline) | | |
| Ours: + opening/closing | | | |
| Ours: + top-hat/black-hat | | | |
| Ours: + morphological gradient | | | |

## 2. Enhancement
| Method | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Base: CLAHE | (= baseline) | | |
| Ours: gamma + CLAHE | | | |
| Ours: unsharp masking + CLAHE | | | |
| Ours: bilateral / NLM denoise + CLAHE | | | |

## 3. Class balancing (imbalanced train set)
| Method | Accuracy | Macro-F1 | No-tumor recall | AUC |
|---|---|---|---|---|
| Base: augmentation only | (= baseline) | | | |
| Ours: class-weighted CE | | | | |
| Ours: weighted random sampler | | | | |
| Ours: focal loss | | | | |
| Ours: SMOTE on CNN features | | | | |
| Ours: Mixup / CutMix | | | | |

## 4. Models
| Model | Params (M) | Accuracy | Macro-F1 | AUC | Train min |
|---|---|---|---|---|---|
| Base: InceptionV3 | 21.8 | | | | |
| Ours: ConvNeXt V2-Tiny | | | | | |
| Ours: DINOv3 (ViT-B/16 or ConvNeXt-T) | | | | | |
| Ours: Swin V2-Tiny (optional) | | | | | |

> An earlier baseline (97.39 % accuracy) was run on the old split (official test folder, 499 images). It is superseded by
> the 70/15/15 split the guide asked for and must not be reported.
