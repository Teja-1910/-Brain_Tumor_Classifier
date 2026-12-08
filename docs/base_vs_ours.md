# Base paper vs ours: comparison tracker

Every row is filled from `outputs/results/results.csv` (test set, macro-averaged). The same fixed split is used for all rows.

## 0. Baseline: base-paper pipeline on 4 classes (InceptionV3)
| Train set | Accuracy | Precision | Sensitivity | Specificity | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| Imbalanced | | | | | | |
| Balanced | | | | | | |

## 1. Morphological operations
| Method | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Base: skull/artifact removal | | | |
| Ours: + opening/closing | | | |
| Ours: + top-hat/black-hat | | | |
| Ours: + morphological gradient | | | |

## 2. Enhancement
| Method | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Base: CLAHE | | | |
| Ours: gamma + CLAHE | | | |
| Ours: unsharp masking + CLAHE | | | |
| Ours: bilateral / NLM denoise + CLAHE | | | |

## 3. Class balancing (imbalanced train set)
| Method | Accuracy | Macro-F1 | No-tumor sensitivity | AUC |
|---|---|---|---|---|
| Base: augmentation only | | | | |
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
