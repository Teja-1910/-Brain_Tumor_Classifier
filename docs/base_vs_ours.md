# Base paper vs ours: comparison tracker

Every row is filled from `results/results.csv` (test set of the fixed 70/15/15 split, 1,174 images, macro-averaged).
The same split and test set are used for all rows.

## 0. Baseline: base-paper pipeline on 4 classes (InceptionV3)
| Train set | Train images | Accuracy | Precision | Recall | Specificity | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| Imbalanced | 5,479 | 0.9949 | 0.9939 | 0.9906 | 0.9982 | 0.9922 | 0.9991 |
| Balanced (undersampled) | 1,676 | 0.9676 | 0.9593 | 0.9683 | 0.9881 | 0.9637 | 0.9969 |

## 1. Morphological operations
Preliminary: before/after images (`results/figures/morphology_*.png`); accuracy rows follow in the next experiments.

| Method | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Base: skull/artifact removal | (= baseline) | | |
| Ours: + opening/closing | | | |
| Ours: + top-hat/black-hat | | | |
| Ours: + morphological gradient | | | |

## 2. Enhancement
Preliminary: images + image-quality measures (`results/tables/enhancement_image_quality.csv`): CLAHE contrast 0.218 /
sharpness 425; gamma + CLAHE 0.234 / 444; unsharp + CLAHE 0.232 / 992. Accuracy rows follow in the next experiments.

| Method | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Base: CLAHE | (= baseline) | | |
| Ours: gamma + CLAHE | | | |
| Ours: unsharp masking + CLAHE | | | |
| Ours: bilateral / NLM denoise + CLAHE | | | |

## 3. Class balancing (imbalanced train set)
| Method | Accuracy | Macro-F1 | No-tumor recall | AUC |
|---|---|---|---|---|
| Base: augmentation only (run 1 / run 2) | 0.9949 / 0.9915 | 0.9922 / 0.9892 | 0.975 / 0.975 | 0.9991 / 0.9984 |
| Ours: class-weighted CE (preliminary) | 0.9940 | 0.9916 | 0.975 | 0.9992 |
| Ours: weighted random sampler | | | | |
| Ours: focal loss | | | | |
| Ours: SMOTE on CNN features | | | | |
| Ours: Mixup / CutMix | | | | |

## 4. Models
| Model | Params (M) | Accuracy | Macro-F1 | AUC | Train min |
|---|---|---|---|---|---|
| Base: InceptionV3, imbalanced (run 1 / run 2) | 21.8 | 0.9949 / 0.9915 | 0.9922 / 0.9892 | 0.9991 / 0.9984 | 15.4 / 13.8 |
| Ours: ConvNeXt V2-Tiny, imbalanced (10 epochs, preliminary) | 27.9 | 0.9898 | 0.9880 | 0.9989 | 10.2 |
| Base: InceptionV3, balanced (run 1 / run 2) | 21.8 | 0.9676 / 0.9600 | 0.9637 / 0.9619 | 0.9969 / 0.9972 | 5.2 / 6.0 |
| Ours: ConvNeXt V2-Tiny, balanced (10 epochs, preliminary) | 27.9 | 0.9702 | 0.9655 | 0.9982 | 3.5 |
| Ours: DINOv3 (ViT-B/16 or ConvNeXt-T) | | | | | |

> Model scope: 2 new models (ConvNeXt V2 + DINOv3), compared with the base paper's InceptionV3.

> Run-to-run noise: the identical baseline scored 99.49 % and 99.15 % in two runs, so differences below ~0.5 points
> are not claimed as improvements.
>
> An earlier baseline (97.39 % accuracy) was run on the old split (official test folder, 499 images). It is superseded by
> the fixed 70/15/15 split and is not reported.

## Final result (notebooks 05 and 06)
Final model: ConvNeXt V2-Tiny 384 px, 3 seeds averaged, chosen on the validation set (weight of DINOv3 = 0 on both sets).

| Metric | Imbalanced: base | Imbalanced: ours | Balanced: base | Balanced: ours |
|---|---|---|---|---|
| Accuracy | 0.9949 | **0.9957** | 0.9676 | **0.9761** |
| Precision | 0.9939 | **0.9953** | 0.9593 | **0.9748** |
| Recall | 0.9906 | **0.9937** | 0.9683 | **0.9814** |
| Specificity | 0.9982 | **0.9985** | 0.9881 | **0.9911** |
| F1 (macro) | 0.9922 | **0.9945** | 0.9637 | **0.9780** |
| AUC | **0.9991** | 0.9990 | 0.9969 | **0.9993** |

Single network, mean of 3 seeds: InceptionV3 0.9901 / 0.9639, ConvNeXt V2 0.9937 / 0.9750 (imbalanced / balanced).
Augmentation study (notebook 04, ConvNeXt V2): classical 0.9940 / 0.9702 > RandAugment 0.9923 / 0.9693 >
AugMix 0.9923 / 0.9651 = TrivialAugment + CutMix/Mixup 0.9923 / 0.9651 > TrivialAugment 0.9872 / 0.9634.
