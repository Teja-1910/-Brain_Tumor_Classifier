"""Add explanations to the executed notebooks without changing any code logic.
- comments inside code cells (before a line, or at the end of a line)
- a short "what this cell does" markdown cell before each code cell
- "Observations" markdown cells after result cells
- contents / code-organisation text in the first cell
Then verifies that every code cell has an identical AST (same program) and all outputs are untouched.
Run once on the freshly downloaded executed notebooks (project root): python scripts/document_notebooks.py
The "Observations" texts quote the current results: update them if the notebooks are re-run."""
import ast
import copy
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

SETUP_MD = ("**Setup.** Finds the project code. On Kaggle it downloads the code from GitHub and installs the extra "
            "libraries (timm: pretrained models, albumentations: augmentation, grad-cam: heatmaps).")
SETUP_COMMENTS = [
    ("before", 'REPO = "', "# GitHub repository with the project code"),
    ("before", "def find_root():", "# Look for the folder that contains src/ (local laptop, Kaggle or Colab)"),
    ("inline", "ROOT = find_root()", "None if the code is not downloaded yet"),
    ("before", "sys.path.insert(0, str(ROOT))", "# Make `from src... import ...` work"),
]
IMPORT_COMMENTS = [
    ("before", "import json", "# Standard libraries: numpy / pandas (tables), matplotlib (charts), torch (deep learning), cv2 (images)"),
    ("before", "from src.config import", "# Project code from the src/ folder"),
    ("before", "seed_everything(SEED)", "# Fix the random seed so that every run gives the same result"),
    ("inline", "DEVICE = get_device()", "GPU if available, otherwise CPU"),
    ("inline", "DATA_ROOT = find_dataset_root()", "folder with the downloaded dataset"),
    ("inline", "WORK = work_dir()", "where all outputs are written"),
    ("before", "FIG, TAB, MET, CKPT =", "# Output folders: figures (charts), tables, metrics, checkpoints (trained models)"),
]

NB01 = {
    "intro_append": """
## Contents
1. **Dataset analysis**: source, cleaning, images per class, sample MRIs
2. **Preprocessing (base paper)**: morphological skull removal and CLAHE, with the code
3. **Fixed data split**: 70 / 15 / 15, class counts per split
4. **Baseline model**: InceptionV3 training, test metrics, confusion matrix, curves, ROC
5. **Summary**

## How the code is organised
This notebook shows the steps and their results; the reusable code is in the `src/` folder of the repository.

| File | What it does |
|---|---|
| `src/data.py` | finds the images, removes duplicates, creates the fixed split, loads images for training |
| `src/preprocessing.py` | skull removal (morphology), CLAHE, and the proposed preprocessing pipelines |
| `src/models.py` | builds the ImageNet-pretrained models (InceptionV3, ConvNeXt V2) |
| `src/train.py` | training loop: AdamW optimiser, learning-rate warm-up + cosine decay, mixed precision, early stopping |
| `src/evaluate.py` | metrics (accuracy, precision, recall, specificity, F1, AUC) and charts |
| `src/experiment.py` | one complete experiment (train → test → save); on Kaggle's 2 GPUs it runs two experiments at the same time, which halves the time |
""",
    "before": {
        1: SETUP_MD,
        2: "**Imports and settings.** All experiment settings are in one place: model, preprocessing, epochs, batch size, "
           "learning rate. The random seed is fixed so the results can be reproduced.",
        4: "**Load the dataset split and the cleaning report.** The split was created once and saved in `data/splits/`; "
           "every run loads the same files. The tables show the images per class before and after cleaning.",
        5: "**Bar chart:** images per class, before and after cleaning.",
        6: "**Five random MRIs per class**, as downloaded (the size in pixels is shown under each image).",
        8: "**The preprocessing steps on real images:** original → skull removed → CLAHE, two examples per class.",
        9: "**The code of the preprocessing functions**, printed from `src/preprocessing.py`.",
        10: "**Preprocess every image once and save it.** Training then reads these ready images, which is much faster "
            "than repeating skull removal and CLAHE in every epoch. Files are named by their MD5 fingerprint.",
        12: "**Class counts in each split** (table and chart). The split files are also copied to `results/splits/`.",
        14: "**Train the two baseline models** (imbalanced and balanced training set). Each run trains, keeps the epoch with "
            "the best validation macro-F1, evaluates that model once on the test set, and saves the model, metrics and predictions.",
        15: "**Test-set metrics** of both models.",
        16: "**Charts for each model:** training curves, confusion matrix, ROC curves and the per-class table.",
        17: "**Imbalanced vs balanced training set**, side by side.",
        19: "Prints the summary and the list of saved files.",
    },
    "after": {
        4: "**Observations:** 9,257 images were downloaded and 7,827 remain after removing duplicates and conflicting labels. "
           "The classes are imbalanced: glioma has 3,155 images but no tumor only 594 (5.3 : 1).",
        8: "**Observations:** skull removal keeps only the brain region, and CLAHE makes tissue boundaries and lesions clearly "
           "visible. For sagittal and coronal slices where the brain cannot be separated reliably, the whole head is kept, "
           "so no tumour tissue is lost.",
        12: "**Observations:** 5,479 / 1,174 / 1,174 images (70 / 15 / 15 %), with the same class proportions in every split. "
            "The balanced training set has 419 images per class (1,676 in total).",
        16: "**Observations:**\n"
            "* **Imbalanced training set:** 6 mistakes out of 1,174 test images. Glioma, meningioma and pituitary are each "
            "above 99 % recall; *no tumor* is the weakest class (78 of 80, 97.5 %), and it is also the rarest. The loss falls "
            "quickly in the first 4 epochs, then the model improves slowly.\n"
            "* **Balanced training set:** 38 mistakes; meningioma is affected most (95.1 % recall).",
        17: "**Observation:** discarding 69 % of the training images to balance the classes lowers every metric "
            "(accuracy 99.49 % → 96.76 %). This motivates the proposed balancing methods, which keep all the data.",
    },
    "comments": {
        1: SETUP_COMMENTS,
        2: IMPORT_COMMENTS + [
            ("inline", 'MODEL_KEY  = "inceptionv3"', "the base paper's model"),
            ("inline", 'PIPELINE   = "base_paper"', "base paper: skull removal + CLAHE"),
            ("inline", 'VARIANTS   = ["imbalanced", "balanced"]', "train once on each training set"),
            ("inline", "EPOCHS     =", "maximum passes over the training images"),
            ("inline", "BATCH_SIZE =", "images per training step"),
            ("inline", "LR, WEIGHT_DECAY, PATIENCE =", "learning rate, weight decay, early-stopping patience (epochs)"),
        ],
        4: [("before", 'if (SPLIT_DIR / "test.csv").exists():', "# Load the fixed split (created once, then reused by every experiment)"),
            ("before", "counts = pd.DataFrame(", "# Table: images per class before and after cleaning"),
            ("before", "cleaning = pd.Series(", "# Table: what the cleaning step removed")],
        5: [("before", "fig, ax = plt.subplots(", "# Grouped bar chart: downloaded vs after cleaning, for each class"),
            ("before", "fig.tight_layout()", "# Save the chart in results/figures/")],
        6: [("before", "N_SAMPLES = 5", "# Show 5 random images per class (fixed seed, so always the same images)"),
            ("inline", "pool = pd.concat(", "all cleaned images (train + val + test)"),
            ("before", "for r, cls in enumerate(CLASSES):", "# One row per class"),
            ("before", "fig.tight_layout()", "# Save the chart in results/figures/")],
        8: [("before", "def skull_removed(img):", "# Skull removal only (no CLAHE), to show the intermediate step"),
            ("inline", "mask = brain_mask(gray)", "morphology finds the brain region"),
            ("inline", "return pad_to_square(", "keep the brain, crop to it, pad to a square"),
            ("before", "stages = [", "# The three stages shown side by side"),
            ("before", "for r, cls in enumerate(CLASSES):", "# One row per class, two example images per row"),
            ("before", "fig.tight_layout()", "# Save the chart in results/figures/")],
        10: [("inline", "all_imgs = pd.concat(", "every cleaned image once"),
             ("before", "IMG_DIR = cache_split(", "# Returns the folder with the ready images (images already processed are skipped)")],
        12: [("before", "summary = split_summary(", "# Count the images per class in each split"),
             ("before", "total = summary.loc", "# Percentage of images in train / val / test"),
             ("before", '(OUT / "splits").mkdir', "# Copy the split files into results/splits/"),
             ("before", "fig, ax = plt.subplots(", "# Bar chart of the class counts per split")],
        14: [("before", "jobs = [make_job(", "# One training run per training set (imbalanced, balanced), with the settings above"),
             ("before", "run_jobs(jobs, RESULTS_CSV)", "# Train, keep the best epoch on validation, test once, save everything (2 GPUs: both runs at once)")],
        15: [("before", "records = {", "# Read the saved metrics of each run"),
             ("before", "table = pd.DataFrame({", "# One row per training set, one column per metric"),
             ("inline", "N_TEST = int(", "number of test images")],
        16: [("before", "for job in jobs:", "# For each run: training curves, confusion matrix, ROC curves, per-class table"),
             ("inline", "y_test = np.load(", "true classes of the test images")],
        17: [("before", "ax = table.iloc", "# Bar chart: the six metrics for both training sets")],
        19: [("before", "imb, bal = table.loc", "# Summary in words (numbers are read from the table above)"),
             ("before", "Saved outputs in", "# List every file saved in results/")],
    },
}

NB02 = {
    "intro_append": """
## Contents
1. **Morphological operations**: base paper vs ours (images)
2. **Contrast enhancement**: CLAHE vs ours (images and image-quality measures)
3. **Class balancing**: augmentation only vs class-weighted loss
4. **Model comparison**: InceptionV3 vs ConvNeXt V2
5. **Summary**

The code is organised as described in notebook 01 (`src/` folder). The new methods are in `src/preprocessing.py`
(morphology and enhancement) and `src/train.py` (class-weighted loss).
""",
    "before": {
        1: SETUP_MD,
        2: "**Imports and settings.** `FULL` = the baseline's training settings (up to 25 epochs); `SHORT` = a shorter "
           "schedule for ConvNeXt V2 (up to 10 epochs) in these preliminary runs. Baseline results from notebook 01 are reused.",
        4: "**What each morphological operation does** on one glioma MRI, then **base paper vs ours** on one image per class.",
        6: "**Enhancement images** for one image per class, then **three image-quality measures** averaged over 200 test "
           "images (50 per class).",
        8: "**Train the new runs:** InceptionV3 with class-weighted loss, and ConvNeXt V2 on both training sets "
           "(any missing baseline run is trained too). With 2 GPUs, two runs train at the same time.",
        9: "**Comparison tables and chart** (test set): class balancing (section 3) and models (section 4).",
        10: "**Training curves and confusion matrices** of the new runs.",
        12: "Prints the summary.",
    },
    "after": {
        4: "**Observations:** top-hat / black-hat raises local contrast and makes the texture inside the brain more visible; "
           "the gradient adds edge detail and sharpens tumour boundaries. Both keep the base paper's skull removal and CLAHE, "
           "so only the morphology step differs.",
        6: "**Observations:** CLAHE doubles the contrast of the raw brain image (0.110 → 0.218). Gamma + CLAHE gives the "
           "highest contrast (0.234); unsharp masking + CLAHE more than doubles sharpness (425 → 992) and keeps the most "
           "information (entropy 6.36). Better image-quality numbers do not automatically mean better classification: this "
           "is tested by training in the next experiments.",
        9: "**Observations:**\n"
           "* **Class-weighted loss:** 99.40 % accuracy vs 99.15 % for the baseline run in this notebook (99.49 % in notebook "
           "01). The identical baseline varies by about 0.3 points between runs, so the two methods perform on par; "
           "no-tumor recall is 97.5 % in all runs.\n"
           "* **ConvNeXt V2 (only 10 epochs):** the best model on the balanced training set (97.02 % vs 96.00 % accuracy, "
           "AUC 0.998 vs 0.997), and within 0.2 points of InceptionV3 on the full training set (98.98 % vs 99.15 %).",
        10: "**Observations:** all runs converge smoothly. ConvNeXt V2 reaches almost 100 % training accuracy within a few "
            "epochs, and its validation accuracy levels off by epoch 7.",
    },
    "comments": {
        1: SETUP_COMMENTS,
        2: IMPORT_COMMENTS + [
            ("inline", 'SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"', "tiny CPU run that only checks the code works"),
            ("before", "BASE_MODEL, NEW_MODEL =", "# The base paper's model and the new model"),
            ("inline", 'PIPELINE = "base_paper"', "all runs use the base paper's preprocessing"),
            ("before", "FULL = dict(", "# FULL: the baseline's settings (25 epochs); SHORT: shorter schedule for ConvNeXt V2 (10 epochs)"),
            ("inline", "CACHE_SIZE = 384", "pre-processed images are stored at 384x384"),
            ("inline", 'SPLIT_DIR = ROOT / "data" / "splits"', "the fixed split from notebook 01"),
            ("before", "if not SMOKE_TEST and not RESULTS_CSV.exists()", "# Reuse the baseline results if notebook 01 already ran"),
            ("inline", "splits = load_splits(SPLIT_DIR)", "same train / val / test images as notebook 01"),
        ],
        4: [("before", "def skull_stripped(img):", "# Skull removal only (the base paper's morphology), without CLAHE"),
            ("before", "rel = splits[", "# Part 1: what each operation does, on one glioma test image"),
            ("inline", "large = _ellipse(", "~17 px structuring element: lesion-sized details"),
            ("inline", "edge = _ellipse(", "small element (~3 px): edges"),
            ("before", "fig, axes = plt.subplots(1, len(panels)", "# Show the five panels in one row"),
            ("before", "def comparison_grid(", "# Part 2: helper that shows one test image per class through several pipelines"),
            ("before", 'comparison_grid([("original"', "# Original vs base paper vs our two morphology pipelines")],
        6: [("before", "no_enh = lambda", "# Part 1: enhancement images (skull removed without enhancement is the starting point)"),
            ("before", "def quality(gray):", "# Part 2: three image-quality measures, computed on the brain pixels only"),
            ("inline", "brain = gray[gray > 0]", "brain pixels (the background is 0)"),
            ("before", 'return {"RMS contrast"', "# contrast = spread of intensities; sharpness = variance of the Laplacian (edges); entropy = information"),
            ("before", "methods = {", "# The four versions to compare"),
            ("before", "sample = splits", "# 50 test images per class (200 in total), fixed seed"),
            ("inline", "iq = pd.DataFrame(rows)", "average per method"),
            ("before", "fig, axes = plt.subplots(1, 3", "# One bar chart per measure")],
        8: [("before", "all_imgs = pd.concat(", "# Preprocess all images once (reuses notebook 01's cache if it exists)"),
            ("before", "prev = pd.read_csv(", "# Which runs already have results? (the baseline from notebook 01)"),
            ("before", "cw_job = make_job(", "# New runs: InceptionV3 + class-weighted loss, and ConvNeXt V2 on both training sets"),
            ("before", "results = run_jobs(", "# Train all runs (2 GPUs: two at a time) and evaluate each once on the test set")],
        9: [("before", "results = pd.read_csv(", "# Read all results and pick the rows needed for the tables"),
            ("before", "METRICS = {", "# Column names for the tables"),
            ("replace", "# ---- point 3: augmentation only vs class weights", "# ---- 3 · Class balancing: augmentation only vs class-weighted loss"),
            ("before", 'p3.loc["Δ (pts)"]', "# Difference in percentage points (ours minus base)"),
            ("replace", "# ---- point 4: InceptionV3 vs ConvNeXt V2, imbalanced vs balanced",
             "# ---- 4 · Model comparison: InceptionV3 vs ConvNeXt V2, imbalanced vs balanced"),
            ("before", "fig, axes = plt.subplots(1, 2", "# Charts: left = class balancing, right = macro-F1 per model and training set")],
        10: [("before", "for job in [cw_job", "# Training curves and confusion matrix for each new run")],
        12: [("before", "b, c = p3.iloc", "# Summary in words (numbers are read from the tables above)")],
    },
}


def add_comments(src, ops, where):
    lines = src.split("\n")
    for kind, anchor, text in ops:
        idx = next((i for i, l in enumerate(lines) if anchor in l), None)
        assert idx is not None, f"{where}: anchor not found: {anchor!r}"
        line = lines[idx]
        if kind == "before":
            indent = line[: len(line) - len(line.lstrip())]
            lines.insert(idx, indent + text)
        elif kind == "inline":
            assert "#" not in line, f"{where}: line already has '#': {line!r}"
            lines[idx] = f"{line}  # {text}"
        elif kind == "replace":
            lines[idx] = line.replace(anchor, text)
    return "\n".join(lines)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def process(path, spec):
    p = Path(path)
    nb = json.loads(p.read_text(encoding="utf-8"))
    old = copy.deepcopy(nb["cells"])
    new_cells = []
    for i, c in enumerate(nb["cells"]):
        if i == 0:
            c["source"] = ("".join(c["source"]).rstrip("\n") + "\n" + spec["intro_append"]).splitlines(keepends=True)
        if i in spec["before"]:
            new_cells.append(md(spec["before"][i]))
        if i in spec["comments"]:
            src = "".join(c["source"])
            c["source"] = add_comments(src, spec["comments"][i], f"{p.name}[{i}]").splitlines(keepends=True)
        new_cells.append(c)
        if i in spec["after"]:
            new_cells.append(md(spec["after"][i]))
    # verify: same code cells, same program (AST), same outputs
    old_code = [c for c in old if c["cell_type"] == "code"]
    new_code = [c for c in new_cells if c["cell_type"] == "code"]
    assert len(old_code) == len(new_code)
    for a, b in zip(old_code, new_code):
        assert ast.dump(ast.parse("".join(a["source"]))) == ast.dump(ast.parse("".join(b["source"]))), "code changed!"
        assert a["outputs"] == b["outputs"] and a.get("execution_count") == b.get("execution_count")
    nb["cells"] = new_cells
    p.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_com = sum(1 for c in new_code for l in "".join(c["source"]).splitlines() if "#" in l)
    print(f"{p.name}: {len(old)} -> {len(new_cells)} cells, {len(new_code)} code cells with identical logic and outputs, "
          f"{n_com} comment lines")


process("notebooks/01_baseline.ipynb", NB01)
process("notebooks/02_proposed_methods.ipynb", NB02)
