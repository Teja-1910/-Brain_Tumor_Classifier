# Base paper vs ours: comparison tracker

Every row is filled from `results/results.csv` and `results/tables/` (test set of the fixed 70/15/15 split, 1,174 images, macro-averaged).
The same split and test set are used for all rows.

## 0. Baseline: base-paper pipeline on 4 classes (InceptionV3)
| Train set | Train images | Accuracy | Precision | Recall | Specificity | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| Imbalanced | 5,479 | 0.9949 | 0.9939 | 0.9906 | 0.9982 | 0.9922 | 0.9991 |
| Balanced (undersampled) | 1,676 | 0.9676 | 0.9593 | 0.9683 | 0.9881 | 0.9637 | 0.9969 |

## 1. Morphological operations (notebook 06, Part A: InceptionV3, only the preprocessing changes)
Before/after images: `results/figures/morphology_*.png` (notebook 02). Accuracy: `results/tables/preprocessing_accuracy_comparison.csv`.

| Method | Imbalanced: accuracy | Macro-F1 | AUC | Balanced: accuracy | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| Base: skull/artifact removal + CLAHE | **0.9949** | **0.9922** | 0.9991 | **0.9676** | **0.9637** | 0.9969 |
| Ours: + opening/closing | 0.9889 | 0.9845 | 0.9990 | 0.9642 | 0.9634 | 0.9970 |
| Ours: + top-hat/black-hat | 0.9932 | 0.9902 | **0.9996** | 0.9651 | 0.9632 | **0.9974** |
| Ours: + morphological gradient | 0.9821 | 0.9796 | 0.9979 | 0.9591 | 0.9598 | 0.9962 |
| Ours: all three combined | 0.9872 | 0.9842 | 0.9990 | 0.9472 | 0.9461 | 0.9950 |

Extra morphology does not improve on the base paper's skull removal (closest: top-hat/black-hat, within run-to-run noise).

## 2. Enhancement (notebook 06, Part A: InceptionV3, only the preprocessing changes)
Images and image-quality measures: notebook 02 (`results/tables/preprocessing_quality_all_methods.csv`).

| Method | Imbalanced: accuracy | Macro-F1 | AUC | Balanced: accuracy | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| Base: CLAHE | **0.9949** | 0.9922 | 0.9991 | 0.9676 | 0.9637 | 0.9969 |
| Ours: gamma + CLAHE | **0.9949** | **0.9945** | 0.9989 | 0.9651 | 0.9669 | 0.9974 |
| Ours: unsharp masking + CLAHE | 0.9923 | 0.9892 | **0.9998** | 0.9659 | 0.9663 | 0.9971 |
| Ours: bilateral denoise + CLAHE | 0.9889 | 0.9879 | 0.9992 | **0.9753** | **0.9749** | **0.9984** |
| Ours: NLM denoise + CLAHE | 0.9906 | 0.9898 | 0.9990 | 0.9659 | 0.9644 | 0.9961 |

Gamma + CLAHE equals the base accuracy with a higher macro-F1 and no-tumor recall 1.000 (imbalanced); bilateral + CLAHE
is +0.77 points on the balanced set. Sharpness and test macro-F1 are not correlated (r = +0.06).

## 3. Class balancing (notebook 03, InceptionV3, base-paper preprocessing)
Imbalanced training set:

| Method | Accuracy | Macro-F1 | No-tumor recall | AUC |
|---|---|---|---|---|
| Base: augmentation only (run 1 / run 2) | 0.9949 / 0.9915 | 0.9922 / 0.9892 | 0.975 / 0.975 | 0.9991 / 0.9984 |
| Ours: class-weighted CE | 0.9940 | 0.9916 | 0.975 | 0.9992 |
| Ours: weighted random sampler | 0.9847 | 0.9768 | 0.950 | 0.9981 |
| Ours: focal loss | 0.9881 | 0.9882 | 0.988 | 0.9990 |
| Ours: SMOTE on CNN features | **0.9957** | **0.9932** | 0.975 | 0.9990 |
| Ours: Mixup / CutMix | 0.9898 | 0.9880 | 0.988 | 0.9982 |

Balanced training set:

| Method | Accuracy | Macro-F1 | No-tumor recall | AUC |
|---|---|---|---|---|
| Base: augmentation only | **0.9676** | **0.9637** | 0.975 | 0.9969 |
| Ours: focal loss | 0.9549 | 0.9575 | 1.000 | 0.9971 |
| Ours: Mixup / CutMix | 0.9591 | 0.9581 | 0.975 | 0.9964 |

## 4. Models (notebook 05, test set, mean of 3 seeds, one network each)
| Model | Params (M) | Imbalanced: accuracy | Macro-F1 | AUC | Balanced: accuracy | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|
| Base: InceptionV3, 299 px | 21.8 | 0.9901 | 0.9871 | **0.9992** | 0.9639 | 0.9608 | 0.9965 |
| Ours: ConvNeXt V2-Tiny, 384 px | 27.9 | **0.9937** | **0.9916** | 0.9979 | **0.9750** | **0.9755** | **0.9987** |
| Ours: DINOv3 ViT-B/16 | 85.6 | 0.9901 | 0.9861 | 0.9969 | 0.9708 | 0.9717 | 0.9978 |

## 5. Random erasing (notebook 06, Part B: ConvNeXt V2-Tiny 384 px, final recipe, mean of 3 seeds)
| Augmentation | Imbalanced: accuracy | Macro-F1 | Balanced: accuracy | Macro-F1 | No-tumor recall (balanced) |
|---|---|---|---|---|---|
| Classical only | 0.9932 | 0.9903 | 0.9750 | 0.9742 | 0.983 |
| Classical + random erasing | **0.9937** | **0.9916** | 0.9750 | **0.9755** | **0.988** |

> Model scope: 2 new models (ConvNeXt V2 + DINOv3), compared with the base paper's InceptionV3.

> Run-to-run noise: the identical baseline scored 99.49 % and 99.15 % in two runs, so differences below ~0.5 points
> are not claimed as improvements.
>
> An earlier baseline (97.39 % accuracy) was run on the old split (official test folder, 499 images). It is superseded by
> the fixed 70/15/15 split and is not reported.

## Final result (notebooks 05 and 06)
Final model: ConvNeXt V2-Tiny 384 px, 3 seeds averaged, chosen on the validation set (notebook 06, Part C: weight of
DINOv3 = 0 on both sets). Wrong test images: 5 vs 6 (imbalanced), 28 vs 38 (balanced).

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
