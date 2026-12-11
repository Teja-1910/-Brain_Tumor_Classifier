# Ablation study: what each part of the proposed method contributes

**Notebook:** `notebooks/06_ablation_study.ipynb` · **Outputs:** `results/tables/`, `results/figures/` · same fixed
70/15/15 split and the same 1,174 test images as every other notebook; both training sets (imbalanced 5,479 images,
balanced 1,676 images).

## Why an ablation study
The final method (notebook 05) changes several things at once compared with the base paper: preprocessing, augmentation
and model. An ablation study changes **one thing at a time** and keeps everything else equal, so each difference in the
results can be traced back to that one change.

| Part | What changes | What stays the same |
|---|---|---|
| A · Preprocessing | 4 morphology + 4 enhancement pipelines vs the base paper's skull removal + CLAHE | InceptionV3, base-paper augmentation and training schedule |
| B · Augmentation | random erasing on vs off | ConvNeXt V2-Tiny 384 px, final training recipe, 3 seeds each |
| C · Model | weight of ConvNeXt V2 vs DINOv3 in the final prediction (0, 0.1, …, 1) | the saved predictions of notebook 05 |

**Reading small differences.** Two identical training runs can differ by about 0.3 accuracy points from randomness alone.
On the imbalanced set one test image is worth 0.09 points.

## Part A · Preprocessing (InceptionV3, test set)
| Method | Imbalanced: accuracy | Macro-F1 | Balanced: accuracy | Macro-F1 |
|---|---|---|---|---|
| **Base: skull removal + CLAHE** | 99.49 % | 0.9922 | 96.76 % | 0.9637 |
| Ours: + opening/closing | 98.89 % | 0.9845 | 96.42 % | 0.9634 |
| Ours: + top-hat/black-hat | 99.32 % | 0.9902 | 96.51 % | 0.9632 |
| Ours: + morphological gradient | 98.21 % | 0.9796 | 95.91 % | 0.9598 |
| Ours: all three combined | 98.72 % | 0.9842 | 94.72 % | 0.9461 |
| Ours: gamma + CLAHE | **99.49 %** | **0.9945** | 96.51 % | 0.9669 |
| Ours: unsharp masking + CLAHE | 99.23 % | 0.9892 | 96.59 % | 0.9663 |
| Ours: bilateral denoise + CLAHE | 98.89 % | 0.9879 | **97.53 %** | **0.9749** |
| Ours: NLM denoise + CLAHE | 99.06 % | 0.9898 | 96.59 % | 0.9644 |

* **Morphology:** none of the extra operations improves on the base paper's skull removal. Too much processing changes the
  fine tissue texture that the network uses; combining all three is the weakest on the balanced set.
* **Enhancement:** gamma + CLAHE equals the base paper's accuracy with a higher macro-F1 and recognises every *no tumor*
  test image (recall 1.000 vs 0.975). Bilateral denoise + CLAHE is the best method on the balanced set (+0.77 points).
* **Image quality is not accuracy:** sharpness and macro-F1 are not correlated (r = +0.06). Top-hat/black-hat gives the
  sharpest images but not the best model.
* **Chosen on validation:** opening/closing (morphology) and NLM + CLAHE (enhancement). They differ from the test-set best,
  which shows that the differences between methods are small; choices are made on validation, never on the test set.

Figures: `preprocessing_accuracy_comparison.png`, confusion matrices of the two validation-chosen methods
(`preprocessing_inceptionv3_ours_open_close_imbalanced_confusion_matrix.png`,
`preprocessing_inceptionv3_ours_nlm_clahe_imbalanced_confusion_matrix.png`).
Tables: `preprocessing_accuracy_comparison.csv`, `preprocessing_quality_vs_accuracy.csv`.

## Part B · Random erasing (ConvNeXt V2-Tiny 384 px, mean of 3 seeds, test set)
| Augmentation | Imbalanced: accuracy | Macro-F1 | Balanced: accuracy | Macro-F1 | No-tumor recall (balanced) |
|---|---|---|---|---|---|
| Classical only | 99.32 % | 0.9903 | 97.50 % | 0.9742 | 0.983 |
| Classical + random erasing | **99.37 %** | **0.9916** | 97.50 % | **0.9755** | **0.988** |

Random erasing gives a small macro-F1 gain on both training sets (+0.13 / +0.14 points). The spread between seeds (up to
0.9 points) is larger than the gain, so random erasing is a useful extra regulariser but not the main source of the
improvement. Figure: `ablation_random_erasing.png`; tables: `ablation_random_erasing.csv`, `ablation_random_erasing_runs.csv`.

## Part C · Final model, chosen on the validation set
The 3 seeds of each network are averaged, then ConvNeXt V2 and DINOv3 are mixed with weight *w* and 1 − *w*. The weight
with the best validation macro-F1 is kept (ties: lower log-loss). On **both** training sets the choice is **w = 1.0**:
ConvNeXt V2 alone. Tables: `final_model_selection_grid_imbalanced.csv`, `final_model_selection_grid_balanced.csv`.

| Metric | Imbalanced: base | **Imbalanced: ours** | Balanced: base | **Balanced: ours** |
|---|---|---|---|---|
| Accuracy | 99.49 % | **99.57 %** | 96.76 % | **97.61 %** |
| Precision (macro) | 99.39 % | **99.53 %** | 95.93 % | **97.48 %** |
| Recall (macro) | 99.06 % | **99.37 %** | 96.83 % | **98.14 %** |
| Specificity (macro) | 99.82 % | **99.85 %** | 98.81 % | **99.11 %** |
| F1 (macro) | 0.9922 | **0.9945** | 0.9637 | **0.9780** |
| AUC (macro, one-vs-rest) | **0.9991** | 0.9990 | 0.9969 | **0.9993** |
| Wrong test images | 6 | **5** | 38 | **28** |

The final model beats the base paper on 11 of 12 metrics (AUC on the imbalanced set: −0.0001).
Figures: `final_model_{imbalanced,balanced}_confusion_matrix.png`, `final_model_{imbalanced,balanced}_roc.png`;
table: `final_model_vs_base_paper.csv`.

## Conclusion
The improvement over the base paper comes mainly from the **model and its training recipe** (ConvNeXt V2 at 384 px with
EMA weights, label smoothing, test-time flip, 3 seeds). Enhancement (gamma or bilateral + CLAHE) and random erasing add
smaller gains, and extra morphology is not needed on top of the base paper's skull removal. Every choice was made on the
validation set; the test set was used only to report the results.

**Run:** Kaggle, GPU T4 x2, 22 training runs in about 3.5 hours (plus about 25 minutes of preprocessing). All runs are
listed in `results/tables/ablation_runs.csv`.
