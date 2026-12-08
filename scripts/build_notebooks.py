"""Generates the project notebooks.

    python scripts/build_notebooks.py          # all notebooks
    python scripts/build_notebooks.py 01       # only notebooks whose file name starts with 01
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

DATASET_URL = "https://www.kaggle.com/datasets/alamshihab075/brain-tumor-mri-dataset-for-deep-learning"

SETUP = """# --- Setup: locate (or clone) the project code -------------------------------------------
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
print("project root:", ROOT)"""

# Output layout shared by every notebook:  results/{figures,tables,metrics,checkpoints,splits}, results/results.csv
RESULTS_DIRS = """WORK = work_dir()
OUT = WORK / ("results_smoke" if SMOKE_TEST else "results")   # the code-check run never touches results/
FIG, TAB, MET, CKPT = OUT / "figures", OUT / "tables", OUT / "metrics", OUT / "checkpoints"
for d in (FIG, TAB, MET, CKPT):
    d.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = OUT / ("smoke_results.csv" if SMOKE_TEST else "results.csv")"""


# =============================================================================================== 01
def nb01_cells():
    return [
md(f"""# 01 · Baseline: dataset analysis, fixed split, base-paper preprocessing, InceptionV3

**Project:** Enhanced Multiclass Brain Tumor Classification Using Deep Learning with Improved Class Balancing
(Mohan Babu University, batch A6-14)

**Base paper:** Pilaoon et al., IEEE 2025: binary glioma classification, morphological skull/artifact removal + CLAHE + augmentation,
InceptionV3 best (99.73 %). This notebook reproduces that pipeline on a **4-class** problem. Its results are the reference row of
every "base paper vs ours" comparison in the subsequent experiments.

**Keywords:** brain tumor classification, MRI, deep learning, transfer learning, InceptionV3, morphological preprocessing,
skull stripping, CLAHE, class imbalance, data augmentation

| Section | Content | Saved in `results/` |
|---|---|---|
| 1 | Dataset analysis: name, source, totals, class counts (bar chart), 5 sample MRIs per class | `figures/dataset_*.png`, `tables/dataset_class_counts.csv` |
| 2 | Base-paper preprocessing: original → skull removed (morphology) → CLAHE, plus its code | `figures/preprocessing_base_paper.png` |
| 3 | Fixed 70/15/15 split: train/val/test CSVs and their class counts | `splits/*.csv`, `tables/split_class_counts.csv` |
| 4 | InceptionV3 baseline: trained model, accuracy/precision/recall/F1/AUC, confusion matrix, loss/accuracy curves | `checkpoints/*.pth`, `tables/baseline_metrics.csv`, `figures/baseline_*.png` |

**Reproducibility (Kaggle):** *Add Input* → the dataset ([link]({DATASET_URL})), or just keep Internet on (it downloads itself).
*Settings* → Accelerator **GPU T4 x2**, Internet **on**. Then *Save Version → Save & Run All*.
The configuration cell must print `device=cuda`. With 2 GPUs the two trainings run at the same time (about 15–20 min)."""),

code(SETUP),

code("""import json, shutil, time, inspect
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, cv2

from src.config import CLASSES, SEED, KAGGLE_DATASET, find_dataset_root, work_dir
from src.data import (discover_images, clean_dataset, make_splits, save_splits, load_splits, split_summary,
                      SPLIT_FILES)
from src.preprocessing import PIPELINES, brain_mask, crop_to_mask, pad_to_square, clahe, to_gray, cache_split
from src import preprocessing
from src.experiment import make_job, run_jobs
from src.evaluate import plot_confusion_matrix, plot_roc, plot_history, per_class_table
from src.utils import seed_everything, get_device, save_json, load_json

# ---- experiment configuration ---------------------------------------------------------------
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny CPU run that only checks the code works
MODEL_KEY  = "inceptionv3"
PIPELINE   = "base_paper"
VARIANTS   = ["imbalanced", "balanced"]
EPOCHS     = 2 if SMOKE_TEST else 25
BATCH_SIZE = 8 if SMOKE_TEST else 32
LR, WEIGHT_DECAY, PATIENCE = 2e-4, 1e-4, 6
CACHE_SIZE = 384                                    # pre-processed images are stored at 384x384

seed_everything(SEED)
DEVICE = get_device()
DATA_ROOT = find_dataset_root()
SPLIT_DIR = ROOT / "data" / "splits"                # committed to git, so the split never changes
""" + RESULTS_DIRS + """
print(f"device={DEVICE}  GPUs={torch.cuda.device_count()}  data={DATA_ROOT}  results={OUT}  smoke={SMOKE_TEST}")"""),

# ------------------------------------------------------------------------------------- 1. dataset
md(f"""## 1 · Dataset analysis

* **Name:** Brain Tumor MRI Dataset for Deep Learning (Kaggle, `alamshihab075/brain-tumor-mri-dataset-for-deep-learning`)
* **Source:** {DATASET_URL}
* **Classes:** glioma, meningioma, no tumor, pituitary (T1/T2 axial, sagittal and coronal MRI slices, JPEG)

**Cleaning.** The download contains exact duplicate files and near-identical copies of the same scan.
We drop exact duplicates (MD5 hash), drop near-identical images that carry *different* labels, and keep the remaining near-identical
copies together in one split (Section 3), so the same scan can never be in both train and test."""),

code("""if (SPLIT_DIR / "test.csv").exists():
    splits = load_splits(SPLIT_DIR)
    report = json.loads((SPLIT_DIR / "cleaning_report.json").read_text())
    print("loaded the fixed split from", SPLIT_DIR)
else:                                               # first run only: build the split and save it
    clean, report = clean_dataset(discover_images(DATA_ROOT))
    splits = make_splits(clean)
    save_splits(splits, SPLIT_DIR)
    save_json(report, SPLIT_DIR / "cleaning_report.json")
    print("created and saved the split in", SPLIT_DIR)

counts = pd.DataFrame({"downloaded": report["class_counts_raw"], "after cleaning": report["class_counts_clean"]}).reindex(CLASSES)
counts["% of cleaned"] = (100 * counts["after cleaning"] / counts["after cleaning"].sum()).round(1)
counts.loc["total"] = [counts["downloaded"].sum(), counts["after cleaning"].sum(), 100.0]
counts.to_csv(TAB / "dataset_class_counts.csv")

cleaning = pd.Series({k: v for k, v in report.items() if not isinstance(v, dict)}, name="value")
cleaning.to_csv(TAB / "dataset_cleaning_report.csv")
print(f"Total images downloaded: {report['files_found']}  |  kept after cleaning: {report['images_kept']}  |  "
      f"imbalance (largest / smallest class): {report['imbalance_ratio_max_to_min']} : 1")
display(counts); display(cleaning.to_frame())"""),

code("""fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(CLASSES))
for i, (col, color) in enumerate([("downloaded", "#9db4d3"), ("after cleaning", "#2c5d9b")]):
    bars = ax.bar(x + (i - 0.5) * 0.38, counts.loc[CLASSES, col], 0.38, label=col, color=color)
    ax.bar_label(bars, fontsize=8)
ax.set_xticks(x, CLASSES); ax.set_ylabel("images"); ax.legend()
ax.set_title(f"Images per class: the dataset is imbalanced "
             f"({report['imbalance_ratio_max_to_min']} : 1 between the largest and smallest class)")
fig.tight_layout(); fig.savefig(FIG / "dataset_class_distribution.png", dpi=200); plt.show()"""),

code("""N_SAMPLES = 5
pool = pd.concat([splits["train_imbalanced"], splits["val"], splits["test"]])
fig, axes = plt.subplots(len(CLASSES), N_SAMPLES, figsize=(2.4 * N_SAMPLES, 2.5 * len(CLASSES)))
for r, cls in enumerate(CLASSES):
    for c, rel in enumerate(pool[pool.label == cls].sample(N_SAMPLES, random_state=SEED).relpath):
        img = cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_GRAYSCALE)
        axes[r, c].imshow(img, cmap="gray"); axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, c].set_xlabel(f"{img.shape[1]}×{img.shape[0]}", fontsize=7)
    axes[r, 0].set_ylabel(cls, fontsize=11)
fig.suptitle("Sample MRI images from each class (original, as downloaded)")
fig.tight_layout(); fig.savefig(FIG / "dataset_samples.png", dpi=200); plt.show()"""),

# ------------------------------------------------------------------------------- 2. preprocessing
md("""## 2 · Preprocessing: the base paper's method

1. **Morphological skull / artifact removal** (`brain_mask`): Otsu threshold → **opening** (removes text labels and small artifacts) →
   **erosion** (detaches the skull ring from the brain) → largest connected component = brain → convex hull.
   If the brain found is implausibly small compared with the head (failed segmentation, mostly sagittal/coronal slices), the whole
   head is kept instead, so no tumour tissue is ever thrown away. The image is then masked and cropped to the brain.
2. **CLAHE** (contrast-limited adaptive histogram equalisation, clip 2.0, 8×8 tiles), then padding to a square.
3. **Augmentation** during training only (Section 4): horizontal flip, ±15° rotation, ±10 % zoom, ±5 % shift, brightness/contrast."""),

code("""def skull_removed(img):
    gray = to_gray(img)
    mask = brain_mask(gray)
    return pad_to_square(crop_to_mask(cv2.bitwise_and(gray, gray, mask=mask), mask))

EXAMPLES = 2   # images per class; each shown as original -> skull removed -> CLAHE
stages = [("original", lambda im: to_gray(im)), ("skull removed (morphology)", skull_removed),
          ("+ CLAHE (final input)", PIPELINES[PIPELINE])]
fig, axes = plt.subplots(len(CLASSES), 3 * EXAMPLES, figsize=(2.3 * 3 * EXAMPLES, 2.5 * len(CLASSES)))
for r, cls in enumerate(CLASSES):
    rels = splits["test"][splits["test"].label == cls].sample(EXAMPLES, random_state=SEED).relpath
    for e, rel in enumerate(rels):
        img = cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_UNCHANGED)
        for s, (title, fn) in enumerate(stages):
            ax = axes[r, 3 * e + s]
            ax.imshow(fn(img), cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=8)
    axes[r, 0].set_ylabel(cls, fontsize=11)
fig.suptitle("Base-paper preprocessing: original → morphological skull removal → CLAHE")
fig.tight_layout(); fig.savefig(FIG / "preprocessing_base_paper.png", dpi=200); plt.show()"""),

code("""# The code of these steps (from src/preprocessing.py)
for fn in (preprocessing.brain_mask, preprocessing.head_mask, preprocessing.clahe, preprocessing.pipeline_base_paper):
    print(inspect.getsource(fn))"""),

code("""# Pre-process every image once and cache it (named by MD5): training reads the cached images.
all_imgs = pd.concat([splits["train_imbalanced"], splits["val"], splits["test"]]).drop_duplicates("md5")
t0 = time.time()
IMG_DIR = cache_split(all_imgs, DATA_ROOT, WORK / "data" / "processed" / f"{PIPELINE}_{CACHE_SIZE}",
                      pipeline=PIPELINE, size=CACHE_SIZE)
print(f"{len(all_imgs)} images pre-processed in {time.time() - t0:.0f}s -> {IMG_DIR}")"""),

# --------------------------------------------------------------------------------------- 3. split
md("""## 3 · Fixed data split (70 / 15 / 15)

Stratified by class, fixed seed 42, near-identical copies of a scan always in the same split (no leakage).
* `train.csv` (70 %): the **imbalanced** training set, as the data comes.
* `train_balanced.csv`: the same training set undersampled to its smallest class (the **balanced** variant).
* `val.csv` (15 %): model selection / early stopping. `test.csv` (15 %): used once, for the final scores.

Every experiment in the project reads these same CSV files (`data/splits/` in the repository; copied to `results/splits/`)."""),

code("""summary = split_summary(splits).rename(columns={"train_imbalanced": "train", "train_balanced": "train (balanced)"})
summary = summary[["train", "val", "test", "train (balanced)"]]
total = summary.loc["total", ["train", "val", "test"]].sum()
pct = (100 * summary.loc["total", ["train", "val", "test"]] / total).round(1)
summary.loc["% of images"] = [*pct, np.nan]
summary.to_csv(TAB / "split_class_counts.csv")
display(summary)

(OUT / "splits").mkdir(exist_ok=True)
for f in [*SPLIT_FILES.values(), "cleaning_report.json"]:
    shutil.copy(SPLIT_DIR / f, OUT / "splits" / f)

fig, ax = plt.subplots(figsize=(9, 3.8))
summary.loc[CLASSES].plot.bar(ax=ax, rot=0)
ax.set_title("Images per class in each split"); ax.set_ylabel("images")
for c in ax.containers:
    ax.bar_label(c, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "split_class_distribution.png", dpi=200); plt.show()"""),

# ------------------------------------------------------------------------------------ 4. baseline
md("""## 4 · Baseline model: InceptionV3 (as in the base paper)

ImageNet-pretrained InceptionV3 (`timm: inception_v3.tv_in1k`, 299×299 input), full fine-tuning with a new 4-class head,
AdamW (lr 2e-4, weight decay 1e-4), 1-epoch warm-up + cosine schedule, mixed precision, batch 32, up to 25 epochs,
base-paper augmentation. The model with the best **validation macro-F1** is kept (early stopping, patience 6), then evaluated
**once** on the test set. Trained twice: on the imbalanced and on the balanced training set."""),

code("""jobs = [make_job(task="baseline", model=MODEL_KEY, pipeline=PIPELINE, variant=v, img_dir=IMG_DIR, out_dir=OUT,
                 split_dir=SPLIT_DIR, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
                 patience=PATIENCE, smoke=SMOKE_TEST) for v in VARIANTS]
t0 = time.time()
run_jobs(jobs, RESULTS_CSV)
print(f"training finished in {(time.time() - t0) / 60:.1f} min")"""),

code("""records = {job["variant"]: load_json(MET / f"{job['tag']}_metrics.json") for job in jobs}
table = pd.DataFrame({
    v: {"Accuracy": r["metrics"]["accuracy"], "Precision (macro)": r["metrics"]["precision_macro"],
        "Recall / sensitivity (macro)": r["metrics"]["sensitivity_macro"],
        "Specificity (macro)": r["metrics"]["specificity_macro"], "F1 (macro)": r["metrics"]["f1_macro"],
        "AUC (macro, one-vs-rest)": r["metrics"]["auc_macro_ovr"],
        "Training images": r["train_images"], "Epochs run": len(r["history"])}
    for v, r in records.items()}).T
table.index.name = "training set"
table.to_csv(TAB / "baseline_metrics.csv")
N_TEST = int(np.load(MET / f"{jobs[0]['tag']}_test_labels.npy").size)
print(f"InceptionV3 baseline, test set ({N_TEST} images)")
display(table.style.format({c: "{:.4f}" for c in table.columns[:6]}).format({c: "{:.0f}" for c in table.columns[6:]}))"""),

code("""for job in jobs:
    v, r = job["variant"], records[job["variant"]]
    y_test = np.load(MET / f"{job['tag']}_test_labels.npy")
    print(f"\\n### {v} training set")
    plot_history(r["history"], FIG / f"baseline_{v}_curves.png", title=f"InceptionV3 · {v}: loss and accuracy"); plt.show()
    plot_confusion_matrix(r["metrics"]["confusion_matrix"], FIG / f"baseline_{v}_confusion_matrix.png",
                          title=f"InceptionV3 · {v} (test set)"); plt.show()
    plot_roc(y_test, np.load(MET / f"{job['tag']}_test_probs.npy"), FIG / f"baseline_{v}_roc.png",
             title=f"InceptionV3 · {v} (test set)"); plt.show()
    pc = per_class_table(r["metrics"])
    pc.to_csv(TAB / f"baseline_{v}_per_class.csv")
    display(pc)"""),

code("""ax = table.iloc[:, :6].T.plot.bar(figsize=(9, 3.8), rot=20, ylim=(max(0, table.iloc[:, :6].values.min() - 0.05), 1.0))
ax.set_title("InceptionV3 baseline: imbalanced vs balanced training set (test set)")
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "baseline_comparison.png", dpi=200); plt.show()"""),

# ------------------------------------------------------------------------------------- 5. summary
md("## 5 · Summary"),

code("""imb, bal = table.loc["imbalanced"], table.loc["balanced"]
print(f\"\"\"Baseline results. InceptionV3 with the base paper's pipeline (morphological skull removal + CLAHE + augmentation)
gives {imb['Accuracy']:.2%} accuracy on the 4-class test set ({N_TEST} images), macro-F1 {imb['F1 (macro)']:.4f},
AUC {imb['AUC (macro, one-vs-rest)']:.4f} when trained on the imbalanced training set ({int(imb['Training images'])} images).
Trained on the balanced (undersampled) set ({int(bal['Training images'])} images) it gives {bal['Accuracy']:.2%} accuracy,
macro-F1 {bal['F1 (macro)']:.4f}, AUC {bal['AUC (macro, one-vs-rest)']:.4f}.
Dataset: {report['images_kept']} images after cleaning, imbalance {report['imbalance_ratio_max_to_min']} : 1.
Next: the proposed morphology and enhancement methods.\"\"\")

print("\\nSaved outputs in", OUT)
for p in sorted(OUT.rglob("*")):
    if p.is_file() and "logs" not in p.parts:
        print(f"  {p.relative_to(OUT)}  ({p.stat().st_size / 1e6:.1f} MB)" if p.suffix == ".pth" else f"  {p.relative_to(OUT)}")"""),
]


# =============================================================================================== 02
def nb02_proposed_methods_cells():
    return [
md("""# 02 · Proposed methods: preliminary experiments (base paper vs ours)

This notebook introduces the proposed improvements to each stage of the base-paper pipeline (morphology, contrast
enhancement, class balancing and model) and compares each one with the reproduced baseline under identical conditions.

**Keywords:** brain tumor classification, MRI, morphological operations, top-hat transform, morphological gradient,
gamma correction, unsharp masking, CLAHE, class imbalance, class-weighted loss, ConvNeXt V2, transfer learning

| Component | Base paper | Proposed (this notebook) | Planned extension |
|---|---|---|---|
| 1. Morphological operations | skull/artifact removal | + top-hat/black-hat, + morphological gradient: before/after images | accuracy for every operation |
| 2. Contrast enhancement | CLAHE | gamma + CLAHE, unsharp masking + CLAHE: images + image-quality measures | accuracy for every method |
| 3. Class balancing | augmentation only | + class-weighted loss (InceptionV3, imbalanced set) | focal loss, weighted sampling, SMOTE, Mixup |
| 4. Model | InceptionV3 | ConvNeXt V2, short training, imbalanced vs balanced: accuracy, F1, AUC | DINOv3, full training |

Everything uses the fixed split, preprocessing and test set of notebook 01, so the baseline is the first row of every table.
If the baseline results are not in `results/results.csv` yet, this notebook trains the baseline too.

**Reproducibility (Kaggle):** Accelerator **GPU T4 x2**, Internet **on**, *Save Version → Save & Run All* (about 20–35 min).
The configuration cell must print `device=cuda`."""),

code(SETUP),

code("""import json, shutil, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, cv2

from src.config import CLASSES, SEED, find_dataset_root, work_dir
from src.data import load_splits
from src.preprocessing import (PIPELINES, PIPELINE_LABELS, cache_split, to_gray, brain_mask, crop_to_mask, pad_to_square,
                               clahe, _ellipse, _scaled_kernel, morph_tophat_contrast)
from src.experiment import make_job, run_jobs
from src.evaluate import plot_confusion_matrix, plot_history
from src.utils import seed_everything, get_device, load_json

SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"
BASE_MODEL, NEW_MODEL = "inceptionv3", "convnextv2_tiny"
PIPELINE = "base_paper"
VARIANTS = ["imbalanced", "balanced"]
FULL = dict(epochs=2 if SMOKE_TEST else 25, batch_size=8 if SMOKE_TEST else 32, lr=2e-4, weight_decay=1e-4, patience=6)
SHORT = dict(epochs=2 if SMOKE_TEST else 10, batch_size=8 if SMOKE_TEST else 32, lr=1e-4, weight_decay=0.05, patience=4)
CACHE_SIZE = 384

seed_everything(SEED)
DEVICE = get_device()
DATA_ROOT = find_dataset_root()
SPLIT_DIR = ROOT / "data" / "splits"
""" + RESULTS_DIRS + """
repo_csv = ROOT / "results" / "results.csv"         # baseline rows committed after notebook 01 ran
if not SMOKE_TEST and not RESULTS_CSV.exists() and repo_csv.exists():
    shutil.copy(repo_csv, RESULTS_CSV)
splits = load_splits(SPLIT_DIR)
print(f"device={DEVICE}  GPUs={torch.cuda.device_count()}  data={DATA_ROOT}  results={OUT}  smoke={SMOKE_TEST}")"""),

# ---------------------------------------------------------------------------------- 1 morphology
md("""## 1 · Morphological operations: base paper vs ours (images)

The base paper uses morphology only to **remove the skull and artifacts**. We add morphology that works *inside* the brain:
* **Top-hat** (image − opening) keeps small **bright** details; **black-hat** (closing − image) keeps small **dark** details.
  `image + top-hat − black-hat` raises local contrast, so lesions stand out.
* **Morphological gradient** (dilation − erosion) marks **edges**; adding it sharpens tumour boundaries.

CLAHE follows in every pipeline, so the only difference is the morphology step."""),

code("""def skull_stripped(img):
    gray = to_gray(img)
    mask = brain_mask(gray)
    return crop_to_mask(cv2.bitwise_and(gray, gray, mask=mask), mask)

rel = splits["test"][splits["test"].label == "glioma"].sample(1, random_state=SEED).relpath.iloc[0]
brain = skull_stripped(cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_UNCHANGED))
large = _ellipse(_scaled_kernel(brain, 1 / 32, minimum=9))
edge = _ellipse(_scaled_kernel(brain, 1 / 170))
panels = [("skull removed (base)", brain),
          ("top-hat: bright details", cv2.morphologyEx(brain, cv2.MORPH_TOPHAT, large)),
          ("black-hat: dark details", cv2.morphologyEx(brain, cv2.MORPH_BLACKHAT, large)),
          ("image + top-hat − black-hat", morph_tophat_contrast(brain)),
          ("gradient: edges", cv2.morphologyEx(brain, cv2.MORPH_GRADIENT, edge))]
fig, axes = plt.subplots(1, len(panels), figsize=(2.8 * len(panels), 3.1))
for ax, (t, im) in zip(axes, panels):
    ax.imshow(im, cmap="gray"); ax.set_title(t, fontsize=9); ax.axis("off")
fig.suptitle("What our morphological operations do (one glioma MRI)")
fig.tight_layout(); fig.savefig(FIG / "morphology_operations.png", dpi=200); plt.show()

def comparison_grid(columns, fname, title):
    fig, axes = plt.subplots(len(CLASSES), len(columns), figsize=(2.5 * len(columns), 2.6 * len(CLASSES)))
    for r, cls in enumerate(CLASSES):
        rel = splits["test"][splits["test"].label == cls].sample(1, random_state=SEED).relpath.iloc[0]
        img = cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_UNCHANGED)
        for c, (t, fn) in enumerate(columns):
            ax = axes[r, c]
            ax.imshow(fn(img), cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(t.replace(": ", ":\\n"), fontsize=8)
        axes[r, 0].set_ylabel(cls, fontsize=10)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(FIG / fname, dpi=200); plt.show()

comparison_grid([("original", to_gray),
                 (PIPELINE_LABELS["base_paper"], PIPELINES["base_paper"]),
                 (PIPELINE_LABELS["ours_tophat"], PIPELINES["ours_tophat"]),
                 (PIPELINE_LABELS["ours_gradient"], PIPELINES["ours_gradient"])],
                "morphology_before_after.png", "Morphology: base paper vs ours (all followed by CLAHE)")"""),

# --------------------------------------------------------------------------------- 2 enhancement
md("""## 2 · Enhancement: CLAHE (base paper) vs ours (images + image-quality measures)

* **Gamma correction** (γ = 0.8) brightens dark and mid tones (dark tumour cores, oedema) before CLAHE.
* **Unsharp masking** (image + (image − blurred)) sharpens edges and fine texture before CLAHE.

Without training, we compare the images and three standard image-quality measures over 200 test images:
**RMS contrast** (spread of intensities), **sharpness** (variance of the Laplacian) and **entropy** (information content)."""),

code("""no_enh = lambda im: pad_to_square(skull_stripped(im))
comparison_grid([("skull removed, no enhancement", no_enh),
                 ("Base: CLAHE", PIPELINES["base_paper"]),
                 (PIPELINE_LABELS["ours_gamma_clahe"], PIPELINES["ours_gamma_clahe"]),
                 (PIPELINE_LABELS["ours_unsharp_clahe"], PIPELINES["ours_unsharp_clahe"])],
                "enhancement_before_after.png", "Enhancement: base paper (CLAHE) vs ours")

def quality(gray):
    brain = gray[gray > 0].astype(np.float64)
    hist = np.bincount(brain.astype(np.uint8), minlength=256) / max(len(brain), 1)
    nz = hist[hist > 0]
    return {"RMS contrast": brain.std() / 255, "sharpness (Laplacian var.)": cv2.Laplacian(gray, cv2.CV_64F)[gray > 0].var(),
            "entropy (bits)": float(-(nz * np.log2(nz)).sum())}

methods = {"no enhancement": no_enh, "Base: CLAHE": PIPELINES["base_paper"],
           PIPELINE_LABELS["ours_gamma_clahe"]: PIPELINES["ours_gamma_clahe"],
           PIPELINE_LABELS["ours_unsharp_clahe"]: PIPELINES["ours_unsharp_clahe"]}
sample = splits["test"].groupby("label").sample(5 if SMOKE_TEST else 50, random_state=SEED, replace=SMOKE_TEST)
rows = []
for rel in sample.relpath:
    img = cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_UNCHANGED)
    for name, fn in methods.items():
        rows.append({"method": name, **quality(cv2.resize(fn(img), (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA))})
iq = pd.DataFrame(rows).groupby("method", sort=False).mean().round(3)
iq.to_csv(TAB / "enhancement_image_quality.csv")
display(iq)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, col in zip(axes, iq.columns):
    bars = ax.bar(range(len(iq)), iq[col], color=["#bbbbbb", "#2c5d9b", "#e07b39", "#3a9b5c"])
    ax.set_xticks(range(len(iq)), [s.replace(": ", ":\\n").replace(" + ", "\\n+ ") for s in iq.index], fontsize=7)
    ax.bar_label(bars, fmt="%.3g", fontsize=7); ax.set_title(col)
fig.suptitle(f"Image-quality measures ({len(sample)} test images, higher = more contrast / sharper / more information)")
fig.tight_layout(); fig.savefig(FIG / "enhancement_image_quality.png", dpi=200); plt.show()"""),

# ------------------------------------------------------------------------- 3 + 4 training runs
md("""## 3 · Class balancing and 4 · Model comparison: training runs

* **Class balancing:** InceptionV3 on the **imbalanced** training set with an **inverse-frequency class-weighted** cross-entropy loss
  (rare classes, e.g. *no tumor*, count more in the loss), compared with the baseline (augmentation only).
* **Model comparison:** **ConvNeXt V2-Tiny** (2023, ImageNet-22k pretrained, 224 px) on the imbalanced and the balanced set, *short training*
  (max 10 epochs, patience 4, AdamW lr 1e-4), compared with the InceptionV3 baseline.

All runs use the base-paper preprocessing (cached once) and augmentation. With 2 GPUs, two runs train at the same time."""),

code("""t0 = time.time()
all_imgs = pd.concat([splits["train_imbalanced"], splits["val"], splits["test"]]).drop_duplicates("md5")
IMG_DIR = cache_split(all_imgs, DATA_ROOT, WORK / "data" / "processed" / f"{PIPELINE}_{CACHE_SIZE}",
                      pipeline=PIPELINE, size=CACHE_SIZE)
print(f"{len(all_imgs)} images pre-processed in {time.time() - t0:.0f}s")

prev = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame(columns=["run_id"])
common = dict(pipeline=PIPELINE, img_dir=IMG_DIR, out_dir=OUT, split_dir=SPLIT_DIR, smoke=SMOKE_TEST)
base_jobs = [make_job(task="baseline", model=BASE_MODEL, variant=v, **common, **FULL) for v in VARIANTS]
missing_base = [j for j in base_jobs if j["run_id"] not in set(prev.run_id)]
print("baseline results found:", len(base_jobs) - len(missing_base), "of", len(base_jobs),
      "-> training the missing ones too" if missing_base else "")

cw_job = make_job(task="balancing", model=BASE_MODEL, variant="imbalanced", class_weights=True, **common, **FULL)
new_jobs = [make_job(task="models", model=NEW_MODEL, variant=v, **common, **SHORT) for v in VARIANTS]
# longest runs first so the two GPUs finish at about the same time
jobs = sorted(missing_base + [cw_job] + new_jobs, key=lambda j: (j["variant"] != "imbalanced", j["model"] != BASE_MODEL))
for j in jobs:
    print("  ", j["run_id"], f"({j['epochs']} epochs max)")
t0 = time.time()
results = run_jobs(jobs, RESULTS_CSV)
print(f"all runs finished in {(time.time() - t0) / 60:.1f} min")"""),

code("""results = pd.read_csv(RESULTS_CSV)
def row(run_id):
    r = results[results.run_id == run_id]
    return None if r.empty else r.iloc[0]

METRICS = {"accuracy": "Accuracy", "precision_macro": "Precision", "sensitivity_macro": "Recall", "f1_macro": "F1 (macro)",
           "auc_macro_ovr": "AUC"}
SENS = {f"sensitivity_{c}": f"recall {c}" for c in CLASSES}

# ---- point 3: augmentation only vs class weights
p3 = pd.DataFrame({"Base: augmentation only": row(base_jobs[0]["run_id"]), "Ours: + class-weighted loss": row(cw_job["run_id"])}).T
p3 = p3[[*METRICS, *[c for c in SENS if c in p3]]].rename(columns={**METRICS, **SENS}).astype(float)
p3.loc["Δ (pts)"] = (p3.iloc[1] - p3.iloc[0]) * 100
p3.to_csv(TAB / "balancing_comparison.csv")
print("3 · Class balancing: InceptionV3, imbalanced training set, test set")
display(p3.round(4))

# ---- point 4: InceptionV3 vs ConvNeXt V2, imbalanced vs balanced
p4 = []
for v in VARIANTS:
    for label, job in [("InceptionV3 (base paper)", base_jobs[VARIANTS.index(v)]), ("ConvNeXt V2-Tiny (ours)", new_jobs[VARIANTS.index(v)])]:
        r = row(job["run_id"])
        if r is not None:
            p4.append({"training set": v, "model": label, **{METRICS[k]: r[k] for k in METRICS},
                       "params (M)": r["params_M"], "epochs": r["epochs_run"], "train min": r["train_minutes"]})
p4 = pd.DataFrame(p4).set_index(["training set", "model"])
p4.to_csv(TAB / "model_comparison.csv")
print("\\n4 · Model comparison: test set (ConvNeXt V2: short training)")
display(p4.round(4))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
p3.iloc[:2][["Accuracy", "F1 (macro)", "AUC", *[SENS[c] for c in SENS if SENS[c] in p3]]].T.plot.bar(ax=axes[0], rot=25)
axes[0].set_title("Point 3: augmentation only vs class-weighted loss (imbalanced set)")
piv = p4["F1 (macro)"].unstack("model")
piv.plot.bar(ax=axes[1], rot=0); axes[1].set_title("Point 4: macro-F1, InceptionV3 vs ConvNeXt V2")
for ax in axes:
    lo = min(c.datavalues.min() for c in ax.containers)
    ax.set_ylim(max(0, lo - 0.05), 1.0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "training_comparison.png", dpi=200); plt.show()"""),

code("""for job in [cw_job, *new_jobs]:
    rec = load_json(MET / f"{job['tag']}_metrics.json")
    name = f"{job['model']} · {job['variant']}" + (" · class weights" if job.get("class_weights") else "")
    plot_history(rec["history"], FIG / f"{job['tag']}_curves.png", title=name); plt.show()
    plot_confusion_matrix(rec["metrics"]["confusion_matrix"], FIG / f"{job['tag']}_confusion_matrix.png",
                          title=f"{name} (test)"); plt.show()"""),

md("## Summary"),

code("""b, c = p3.iloc[0], p3.iloc[1]
lines = ["Proposed methods: preliminary results (same split, preprocessing and test set as the baseline)."]
lines.append(f"1. Morphology: base skull removal vs our top-hat/black-hat and gradient: before/after images in figures/morphology_*.png.")
lines.append("2. Enhancement: CLAHE vs gamma + CLAHE and unsharp + CLAHE: images + quality measures "
             f"(sharpness: CLAHE {iq.loc['Base: CLAHE', 'sharpness (Laplacian var.)']:.0f}, "
             f"unsharp + CLAHE {iq.loc[PIPELINE_LABELS['ours_unsharp_clahe'], 'sharpness (Laplacian var.)']:.0f}).")
lines.append(f"3. Class weights vs augmentation only (InceptionV3, imbalanced): accuracy {b['Accuracy']:.2%} -> {c['Accuracy']:.2%}, "
             f"macro-F1 {b['F1 (macro)']:.4f} -> {c['F1 (macro)']:.4f}"
             + (f", no-tumor recall {b['recall notumor']:.3f} -> {c['recall notumor']:.3f}." if 'recall notumor' in p3 else "."))
for v in VARIANTS:
    if v in p4.index.get_level_values(0):
        t = p4.loc[v]
        lines.append(f"4. {v} set: InceptionV3 F1 {t['F1 (macro)'].iloc[0]:.4f} / AUC {t['AUC'].iloc[0]:.4f} vs "
                     f"ConvNeXt V2 F1 {t['F1 (macro)'].iloc[-1]:.4f} / AUC {t['AUC'].iloc[-1]:.4f} (short training).")
lines.append("Next: accuracy for every morphology / enhancement method, focal loss / weighted sampling / SMOTE / Mixup, DINOv3, full training.")
print("\\n".join(lines))"""),
]


def nb_morphology_full_cells():  # all morphology ops compared by accuracy: not built yet
    return [
md("""# 02 · Our morphological operations vs the base paper

**Question:** does richer morphological processing help InceptionV3 classify 4 tumour classes better than the base paper's
morphology, which is used only for skull/artifact removal?

| Pipeline | Steps | Role |
|---|---|---|
| **Base** `base_paper` | skull/artifact removal → CLAHE | base paper (results from notebook 01) |
| Ours `ours_open_close` | skull removal → **opening + closing** → CLAHE | removes bright specks/noise, fills small dark holes |
| Ours `ours_tophat` | skull removal → **image + top-hat − black-hat** → CLAHE | boosts small bright (lesion) and dark details: local contrast |
| Ours `ours_gradient` | skull removal → **image + 0.5 × morphological gradient** → CLAHE | sharpens tumour / tissue boundaries |
| Ours `ours_morph_combined` | skull removal → all three in sequence → CLAHE | combination |

**Fair comparison:** the only thing that changes is the morphology step. Model (InceptionV3), augmentation, training settings,
the fixed train/val/test split and the test-set metrics are exactly those of the baseline (notebook 01).
Every pipeline runs on the **imbalanced** and the **balanced** training set: 4 × 2 = 8 trainings.

**Reproducibility (Kaggle):** Accelerator **GPU T4 x2**, Internet **on**, then *Save Version → Save & Run All*.
With 2 GPUs, two trainings run at the same time. Check that the configuration cell prints `device=cuda` and `GPUs=2`."""),

code(SETUP),

code("""import json, shutil, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, cv2

from src.config import CLASSES, find_dataset_root, work_dir
from src.data import load_splits, split_summary
from src.preprocessing import (PIPELINES, PIPELINE_LABELS, cache_split, to_gray, brain_mask, crop_to_mask,
                               _ellipse, _scaled_kernel, morph_tophat_contrast)
from src.experiment import make_job, run_jobs, smoke_subset
from src.evaluate import plot_confusion_matrix, plot_roc, plot_history, per_class_table
from src.utils import seed_everything, get_device, load_json

# ---- experiment configuration ---------------------------------------------------------------
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny CPU run that only checks the code works
TASK       = "morphology"
MODEL_KEY  = "inceptionv3"
BASE       = "base_paper"
OURS       = ["ours_open_close", "ours_tophat", "ours_gradient", "ours_morph_combined"]
VARIANTS   = ["imbalanced", "balanced"]
EPOCHS     = 2 if SMOKE_TEST else 25               # identical to the baseline
BATCH_SIZE = 8 if SMOKE_TEST else 32
LR, WEIGHT_DECAY, PATIENCE = 2e-4, 1e-4, 6
CACHE_SIZE = 384

seed_everything(42)
DEVICE = get_device()
DATA_ROOT = find_dataset_root()
SPLIT_DIR = ROOT / "data" / "splits"
""" + RESULTS_DIRS + """

# Start from the results committed in the repo (they hold the baseline rows), so the comparison has the base numbers.
repo_csv = ROOT / "results" / "results.csv"
if not SMOKE_TEST and not RESULTS_CSV.exists() and repo_csv.exists():
    shutil.copy(repo_csv, RESULTS_CSV)
print(f"device={DEVICE}  GPUs={torch.cuda.device_count()}  data={DATA_ROOT}  results={OUT}  smoke={SMOKE_TEST}")"""),

code("""splits = load_splits(SPLIT_DIR)            # the fixed split from notebook 01 (committed in git)
if SMOKE_TEST:
    splits = smoke_subset(splits)
split_summary(splits)"""),

md("""## 1 · What each morphological operation does

Shown on one skull-stripped test MRI. A *structuring element* (here a small disc) slides over the image:
* **Opening** = erosion then dilation: removes bright spots smaller than the disc.
* **Closing** = dilation then erosion: fills dark holes smaller than the disc.
* **Top-hat** = image − opening: only the small **bright** details.
* **Black-hat** = closing − image: only the small **dark** details.
* **Gradient** = dilation − erosion: the **edges / boundaries** of regions."""),

code("""rel = splits["test"][splits["test"].label == "glioma"].relpath.iloc[0]
gray = to_gray(cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_UNCHANGED))
mask = brain_mask(gray)
brain = crop_to_mask(cv2.bitwise_and(gray, gray, mask=mask), mask)

small = _ellipse(_scaled_kernel(brain, 1 / 128))
large = _ellipse(_scaled_kernel(brain, 1 / 32, minimum=9))
edge = _ellipse(_scaled_kernel(brain, 1 / 170))
panels = [
    ("skull-stripped input", brain),
    ("opening", cv2.morphologyEx(brain, cv2.MORPH_OPEN, small)),
    ("closing", cv2.morphologyEx(brain, cv2.MORPH_CLOSE, small)),
    ("top-hat (bright details)", cv2.morphologyEx(brain, cv2.MORPH_TOPHAT, large)),
    ("black-hat (dark details)", cv2.morphologyEx(brain, cv2.MORPH_BLACKHAT, large)),
    ("morphological gradient (edges)", cv2.morphologyEx(brain, cv2.MORPH_GRADIENT, edge)),
    ("image + top-hat − black-hat", morph_tophat_contrast(brain)),
]
fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3))
for ax, (title, im) in zip(axes, panels):
    ax.imshow(im, cmap="gray"); ax.set_title(title, fontsize=9); ax.axis("off")
fig.tight_layout(); fig.savefig(FIG / "morphology_operations.png", dpi=200); plt.show()"""),

md("## 2 · The five pipelines side by side (one test image per class)"),

code("""cols = [BASE, *OURS]
fig, axes = plt.subplots(len(CLASSES), len(cols) + 1, figsize=(2.4 * (len(cols) + 1), 2.5 * len(CLASSES)))
for r, cls in enumerate(CLASSES):
    rel = splits["test"][splits["test"].label == cls].relpath.iloc[0]
    img = cv2.imread(str(DATA_ROOT / rel), cv2.IMREAD_UNCHANGED)
    ims = [("original", to_gray(img))] + [(PIPELINE_LABELS[p], PIPELINES[p](img)) for p in cols]
    for c, (title, im) in enumerate(ims):
        ax = axes[r, c]
        ax.imshow(im, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(title.replace(": ", ":\\n"), fontsize=8)
    axes[r, 0].set_ylabel(cls, fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "morphology_pipelines_by_class.png", dpi=200); plt.show()"""),

code("""# Pre-process every image once per pipeline (CPU, a few minutes each) and cache it.
all_imgs = pd.concat([splits["train_imbalanced"], splits["val"], splits["test"]]).drop_duplicates("md5")
results_so_far = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame(columns=["preprocessing", "model"])
have_base = ((results_so_far.preprocessing == BASE) & (results_so_far.model == MODEL_KEY)).sum() >= len(VARIANTS)
RUN = OURS if have_base else [BASE, *OURS]     # re-train the base only if its results are missing
print("base-paper results found:", have_base, "-> pipelines to train:", RUN)

IMG_DIRS = {}
for p in RUN:
    t0 = time.time()
    IMG_DIRS[p] = cache_split(all_imgs, DATA_ROOT, WORK / "data" / "processed" / f"{p}_{CACHE_SIZE}",
                              pipeline=p, size=CACHE_SIZE)
    print(f"{p}: {len(all_imgs)} images cached in {time.time() - t0:.0f}s")"""),

md("""## 3 · Train InceptionV3 on every pipeline × data variant

Same settings as the baseline. With 2 GPUs the runs are split over both (progress lines are prefixed `[GPU0]` / `[GPU1]`)."""),

code("""jobs = []
for variant in VARIANTS:                      # imbalanced runs first: they are the longest
    for p in RUN:
        jobs.append(make_job(task="baseline" if p == BASE else TASK, model=MODEL_KEY, pipeline=p, variant=variant,
                             img_dir=IMG_DIRS[p], out_dir=OUT, split_dir=SPLIT_DIR, epochs=EPOCHS,
                             batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY, patience=PATIENCE,
                             smoke=SMOKE_TEST))
t0 = time.time()
run_jobs(jobs, RESULTS_CSV)
print(f"all {len(jobs)} runs finished in {(time.time() - t0) / 60:.1f} min")"""),

md("## 4 · Curves, confusion matrices and ROC for every run"),

code("""y_test = splits["test"]["y"].to_numpy()
for job in jobs:
    tag = job["tag"]
    rec = load_json(MET / f"{tag}_metrics.json")
    m = rec["metrics"]
    name = f"{PIPELINE_LABELS[job['pipeline']]} · {job['variant']}"
    print(f"\\n### {name}:  acc {m['accuracy']:.4f} | macro-F1 {m['f1_macro']:.4f} | AUC {m['auc_macro_ovr']:.4f}")
    plot_history(rec["history"], FIG / f"{tag}_curves.png", title=name); plt.show()
    plot_confusion_matrix(m["confusion_matrix"], FIG / f"{tag}_cm.png", title=f"{name} (test)"); plt.show()
    plot_roc(y_test, np.load(MET / f"{tag}_test_probs.npy"), FIG / f"{tag}_roc.png", title=f"{name} (test)"); plt.close("all")
    display(per_class_table(m))"""),

md("## 5 · Summary: base paper vs ours (test set)"),

code("""df = pd.read_csv(RESULTS_CSV)
df = df[(df.model == MODEL_KEY) & df.preprocessing.isin([BASE, *OURS]) & df.task.isin(["baseline", TASK])].copy()
df["method"] = df.preprocessing.map(PIPELINE_LABELS)
df["_order"] = df.preprocessing.map({p: i for i, p in enumerate([BASE, *OURS])})
df = df.sort_values(["data_variant", "_order"])

metric_cols = ["accuracy", "precision_macro", "sensitivity_macro", "specificity_macro", "f1_macro", "auc_macro_ovr"]
tables = {}
for variant in VARIANTS:
    t = df[df.data_variant == variant].set_index("method")[metric_cols + ["epochs_run", "train_minutes"]]
    if PIPELINE_LABELS[BASE] in t.index:
        base = t.loc[PIPELINE_LABELS[BASE]]
        t["Δ acc (pts)"] = ((t.accuracy - base.accuracy) * 100).round(2)
        t["Δ macro-F1 (pts)"] = ((t.f1_macro - base.f1_macro) * 100).round(2)
    tables[variant] = t
    print(f"\\n=== {variant} training set ===")
    display(t)
summary = pd.concat(tables, names=["data_variant"])
summary.to_csv(TAB / "morphology_summary.csv")

fig, axes = plt.subplots(1, len(VARIANTS), figsize=(7 * len(VARIANTS), 4.2), sharey=True)
for ax, variant in zip(np.atleast_1d(axes), VARIANTS):
    t = tables[variant][["accuracy", "f1_macro", "auc_macro_ovr"]]
    t.plot.bar(ax=ax, rot=15)
    ax.set_title(f"{variant} training set"); ax.set_xlabel("")
    ax.set_ylim(max(0, t.values.min() - 0.03), 1.0)
    ax.set_xticklabels([s.get_text().replace(": ", ":\\n") for s in ax.get_xticklabels()], fontsize=8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=6, rotation=90, padding=2)
fig.suptitle("Base-paper morphology vs ours (InceptionV3, test set)")
fig.tight_layout(); fig.savefig(FIG / "morphology_comparison.png", dpi=200); plt.show()"""),

code("""# Plain-language conclusion for the report
for variant, t in tables.items():
    if "Δ macro-F1 (pts)" not in t:
        continue
    ours = t.drop(index=PIPELINE_LABELS[BASE])
    best = ours.f1_macro.idxmax()
    d = ours.loc[best, "Δ macro-F1 (pts)"]
    verdict = "better than" if d > 0 else ("equal to" if d == 0 else "worse than")
    print(f"{variant}: best of ours = '{best}' with macro-F1 {ours.loc[best, 'f1_macro']:.4f} "
          f"({d:+.2f} pts, {verdict} the base paper's {t.loc[PIPELINE_LABELS[BASE], 'f1_macro']:.4f}); "
          f"{(ours['Δ macro-F1 (pts)'] > 0).sum()} of {len(ours)} of our pipelines beat the base.")"""),

md("""**Reading the result.** Differences below about 0.5–1 point can come from training randomness alone (one seed per run).
A pipeline that wins on *both* the imbalanced and the balanced set, with matching gains in sensitivity, is the convincing result."""),
]


NOTEBOOKS = {
    "01_baseline.ipynb": nb01_cells,
    "02_proposed_methods.ipynb": nb02_proposed_methods_cells,
    # "03_morphology_full.ipynb": nb_morphology_full_cells,   # all morphology ops by accuracy, later
}

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for fname, build in NOTEBOOKS.items():
        if wanted and not any(fname.startswith(w) for w in wanted):
            continue
        nb = nbf.v4.new_notebook(cells=build())
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["accelerator"] = "GPU"
        out = ROOT / "notebooks" / fname
        nbf.write(nb, out)
        print("wrote", out)
