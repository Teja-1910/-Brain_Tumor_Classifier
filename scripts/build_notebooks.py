"""Generates notebooks/01_baseline_inceptionv3.ipynb.  Run:  python scripts/build_notebooks.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# 01 · Baseline: data split + InceptionV3 (base-paper pipeline)

**Project:** Enhanced Multiclass Brain Tumor Classification Using Deep Learning with Improved Class Balancing
(Mohan Babu University, batch A6-14)

**Base paper:** Pilaoon et al., IEEE 2025: binary glioma classification, morphological skull/artifact removal + CLAHE + augmentation, InceptionV3 best (99.73 %).

This notebook re-creates the **base paper's pipeline on our 4-class problem**, and every later "ours" experiment is compared against it:

| Step | Base paper (this notebook) | Ours (later notebooks) |
|---|---|---|
| Morphology | Otsu + opening + erosion → largest component → hull (skull / artifact removal) | opening/closing, top-hat/black-hat, gradient |
| Enhancement | CLAHE | gamma, unsharp masking, bilateral/NLM denoise + CLAHE |
| Class balancing | augmentation only | class weights, weighted sampler, focal loss, SMOTE on CNN features, Mixup/CutMix |
| Model | InceptionV3 | ConvNeXt V2, DINOv3, Swin V2 |

**Data:** [Kaggle: Brain Tumor MRI Dataset for Deep Learning](https://www.kaggle.com/datasets/alamshihab075/brain-tumor-mri-dataset-for-deep-learning) (glioma, meningioma, no tumor, pituitary).
It runs twice: on the **imbalanced** training set and on a **balanced** (undersampled) one. Validation and test sets are identical for both.

**How to run on Kaggle:** *Add Input* → search the dataset above → attach it. *Settings* → Accelerator **GPU T4 x2 / P100**, Internet **on**. Then *Run All*.
On Colab, select a GPU runtime and *Run All* (the dataset downloads through `kagglehub`)."""),

code("""# --- Setup: locate (or clone) the project code -------------------------------------------
import os, sys, subprocess
from pathlib import Path

REPO = "https://github.com/Teja-1910/-Brain_Tumor_Classifier.git"

def find_root():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "src" / "data.py").exists():
            return p
    for p in [Path("/kaggle/working/project"), Path("/content/project")]:
        if (p / "src" / "data.py").exists():
            return p
    return None

ROOT = find_root()
if ROOT is None:  # Kaggle / Colab: fetch code from GitHub and install the extra packages
    ROOT = Path("/kaggle/working/project") if Path("/kaggle").exists() else Path("/content/project")
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(ROOT)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0.20", "albumentations>=2.0",
                    "imbalanced-learn", "grad-cam", "kagglehub"], check=True)
sys.path.insert(0, str(ROOT))
print("project root:", ROOT)"""),

code("""import json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, cv2
from torch.utils.data import DataLoader

from src.config import CLASSES, SEED, find_dataset_root, work_dir
from src.data import (discover_images, clean_dataset, make_splits, save_splits, load_splits,
                      split_summary, MRIDataset, build_transforms)
from src.preprocessing import PIPELINES, brain_mask, cache_split, to_gray
from src.models import build_model, count_params
from src.train import fit
from src.evaluate import (predict, compute_metrics, per_class_table, plot_confusion_matrix,
                          plot_roc, plot_history, append_result)
from src.utils import seed_everything, get_device, save_json

# ---- experiment configuration ---------------------------------------------------------------
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny CPU run that only checks the code works
MODEL_KEY  = "inceptionv3"
PIPELINE   = "base_paper"
VARIANTS   = ["imbalanced", "balanced"]
EPOCHS     = 2 if SMOKE_TEST else 25
BATCH_SIZE = 8 if SMOKE_TEST else 32
LR, WEIGHT_DECAY, PATIENCE = 2e-4, 1e-4, 6
CACHE_SIZE = 384                                    # pre-processed images are stored at 384x384
NUM_WORKERS = 0 if os.name == "nt" else 4

seed_everything(SEED)
DEVICE = get_device()
DATA_ROOT = find_dataset_root()
WORK = work_dir()
SPLIT_DIR = ROOT / "data" / "splits"                # committed to git, so the split never changes
OUT = WORK / "outputs"
FIG, CKPT, RES = OUT / "figures", OUT / "checkpoints", OUT / "results"
for d in (FIG, CKPT, RES):
    d.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = RES / ("smoke_results.csv" if SMOKE_TEST else "results.csv")
print(f"device={DEVICE}  data={DATA_ROOT}  outputs={OUT}  smoke={SMOKE_TEST}")"""),

md("""## 1 · Fixed train / val / test split (with de-duplication)

The raw dataset has exact duplicate files, and some **test images also appear in the training folder**.
Training on them would leak the test set and inflate accuracy, so we:
1. drop exact duplicates (MD5),
2. drop every training image that is an exact or near copy (difference-hash ≤ 2 bits) of a test image,
3. keep the official `test` folder as the **test set**, and split the rest 85 / 15 into **train / val** (stratified, seed 42),
4. build the **balanced** variant by undersampling train to its smallest class.

The split is saved as CSVs in `data/splits/` and committed, so every experiment uses exactly the same images."""),

code("""if (SPLIT_DIR / "test.csv").exists():
    splits = load_splits(SPLIT_DIR)
    print("loaded fixed split from", SPLIT_DIR)
    report = json.loads((SPLIT_DIR / "cleaning_report.json").read_text())
else:
    raw = discover_images(DATA_ROOT)
    clean, report = clean_dataset(raw)
    splits = make_splits(clean)
    save_splits(splits, SPLIT_DIR)
    save_json(report, SPLIT_DIR / "cleaning_report.json")
    print("created and saved the split in", SPLIT_DIR)

print(json.dumps(report, indent=2))
summary = split_summary(splits)
summary"""),

code("""if SMOKE_TEST:  # keep a handful of images per class so the CPU run takes a few minutes
    def _few(d, n): return d.groupby("label").head(n).reset_index(drop=True)
    splits = {k: _few(v, 6 if k.startswith("train") else 3) for k, v in splits.items()}

fig, ax = plt.subplots(figsize=(9, 3.8))
summary.drop(index="total").plot.bar(ax=ax, rot=0)
ax.set_title("Images per class in each split (after de-duplication)")
ax.set_ylabel("images")
for c in ax.containers:
    ax.bar_label(c, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "split_class_distribution.png", dpi=200); plt.show()"""),

md("""## 2 · Base-paper pre-processing: morphological skull/artifact removal + CLAHE

`brain_mask`: Otsu threshold → **opening** (removes text/markers) → **erosion** (detaches the skull ring) → largest connected component (= brain) → convex hull.
If the brain found is implausibly small compared with the head (failed segmentation, about 8 % of images, mostly sagittal/coronal slices), the image is cropped to the whole head instead, so no tumour tissue is thrown away.
Then the image is masked, cropped to the brain, enhanced with **CLAHE** (clip 2.0, 8×8 tiles) and padded to a square."""),

code("""fig, axes = plt.subplots(len(CLASSES), 3, figsize=(8, 2.7 * len(CLASSES)))
test_df = splits["test"]
for r, cls in enumerate(CLASSES):
    rel = test_df[test_df.label == cls].relpath.iloc[0]
    img = cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_UNCHANGED)
    gray = to_gray(img)
    for c, (title, im) in enumerate([("original", gray), ("brain mask", brain_mask(gray)),
                                     ("base paper output", PIPELINES[PIPELINE](img))]):
        axes[r, c].imshow(im, cmap="gray"); axes[r, c].axis("off")
        axes[r, c].set_title(f"{cls}: {title}" if c == 0 else title, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / f"preprocessing_{PIPELINE}.png", dpi=200); plt.show()"""),

code("""# Pre-process every image once and cache it (named by MD5): later experiments reuse the cache.
all_imgs = pd.concat(splits.values()).drop_duplicates("md5")
IMG_DIR = cache_split(all_imgs, DATA_ROOT, WORK / "data" / "processed" / f"{PIPELINE}_{CACHE_SIZE}",
                      pipeline=PIPELINE, size=CACHE_SIZE)
print(len(all_imgs), "images cached in", IMG_DIR)"""),

md("""## 3 · Train InceptionV3 and evaluate on the held-out test set

ImageNet-pretrained InceptionV3 (`timm: inception_v3.tv_in1k`, 299×299), full fine-tuning, AdamW, 1-epoch warm-up + cosine LR,
mixed precision, augmentation as in the base paper (flip, ±15° rotation, zoom, shift, brightness/contrast).
The checkpoint with the best **validation macro-F1** is kept (early stopping patience 6). The test set is only used once, at the end."""),

code("""def run_experiment(variant: str) -> dict:
    seed_everything(SEED)
    run_id = f"baseline|{MODEL_KEY}|{PIPELINE}|{variant}"
    tag = run_id.replace("|", "_")
    model, dcfg = build_model(MODEL_KEY, pretrained=True)
    size, mean, std = dcfg["img_size"], dcfg["mean"], dcfg["std"]
    train_df = splits[f"train_{variant}"]
    loaders = {
        "train": DataLoader(MRIDataset(train_df, IMG_DIR, build_transforms(size, mean, std, train=True)),
                            batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True),
        "val": DataLoader(MRIDataset(splits["val"], IMG_DIR, build_transforms(size, mean, std, train=False)),
                          batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS),
        "test": DataLoader(MRIDataset(splits["test"], IMG_DIR, build_transforms(size, mean, std, train=False)),
                           batch_size=BATCH_SIZE * 2, num_workers=NUM_WORKERS),
    }
    print(f"\\n=== {run_id} | train {len(train_df)} | {count_params(model):.1f}M params | input {size}px ===")
    t0 = time.time()
    history = fit(model, loaders["train"], loaders["val"], DEVICE, CKPT / f"{tag}.pt", epochs=EPOCHS,
                  lr=LR, weight_decay=WEIGHT_DECAY, patience=PATIENCE,
                  max_steps_per_epoch=2 if SMOKE_TEST else None)
    train_minutes = (time.time() - t0) / 60

    y_true, probs = predict(model, loaders["test"], DEVICE)
    m = compute_metrics(y_true, probs)
    pd.DataFrame(history).to_csv(RES / f"{tag}_history.csv", index=False)
    save_json({"run_id": run_id, "metrics": m, "history": history}, RES / f"{tag}_metrics.json")
    np.save(RES / f"{tag}_test_probs.npy", probs)
    plot_history(history, FIG / f"{tag}_curves.png", title=f"{MODEL_KEY} · {variant}"); plt.show()
    plot_confusion_matrix(m["confusion_matrix"], FIG / f"{tag}_cm.png", title=f"{MODEL_KEY} · {variant} (test)"); plt.show()
    plot_roc(y_true, probs, FIG / f"{tag}_roc.png", title=f"{MODEL_KEY} · {variant} (test)"); plt.show()
    display(per_class_table(m))
    append_result(RESULTS_CSV, {
        "run_id": run_id, "task": "baseline", "model": MODEL_KEY, "preprocessing": PIPELINE,
        "balancing": "augmentation only", "data_variant": variant, "train_images": len(train_df),
        "epochs_run": len(history), "params_M": round(count_params(model), 1),
        "train_minutes": round(train_minutes, 1)}, m)
    return m

results = {v: run_experiment(v) for v in VARIANTS}"""),

md("## 4 · Summary: imbalanced vs balanced (test set)"),

code("""table = pd.read_csv(RESULTS_CSV)
cols = ["data_variant", "train_images", "accuracy", "precision_macro", "sensitivity_macro",
        "specificity_macro", "f1_macro", "auc_macro_ovr", "epochs_run", "train_minutes"]
table = table[table.task == "baseline"][cols].set_index("data_variant")
display(table)

ax = table[["accuracy", "precision_macro", "sensitivity_macro", "specificity_macro", "f1_macro", "auc_macro_ovr"]].T.plot.bar(
    figsize=(9, 3.8), rot=20, ylim=(max(0, table.iloc[:, 2:8].values.min() - 0.05), 1.0))
ax.set_title("InceptionV3 baseline: imbalanced vs balanced training set (test metrics)")
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "baseline_variant_comparison.png", dpi=200); plt.show()"""),

md("""## Next steps
* `02_morphology.ipynb`: Task 1, our morphological operations vs base-paper skull removal
* `03_enhancement.ipynb`: Task 2, gamma / unsharp / denoise + CLAHE vs CLAHE
* `04_class_balancing.ipynb`: Task 3, class weights, weighted sampler, focal loss, SMOTE on features, Mixup/CutMix
* `05_models.ipynb`: Task 4, ConvNeXt V2, DINOv3, Swin V2 vs InceptionV3
* `06_gradcam_and_demo.ipynb`: Grad-CAM, prediction on unseen images, Gradio demo

All of them append to `outputs/results/results.csv`, so the final "base paper vs ours" tables come from one file."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
out = ROOT / "notebooks" / "01_baseline_inceptionv3.ipynb"
nbf.write(nb, out)
print("wrote", out)
