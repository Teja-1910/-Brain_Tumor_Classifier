"""Project-wide constants and path discovery (works locally, on Kaggle and on Colab)."""
from __future__ import annotations

import os
from pathlib import Path

# Canonical class order. Index = label id everywhere in the project.
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

KAGGLE_DATASET = "alamshihab075/brain-tumor-mri-dataset-for-deep-learning"
SEED = 42

# Folder names in the raw dataset -> canonical class names.
_ALIASES = {
    "glioma": "glioma", "gliomatumor": "glioma",
    "meningioma": "meningioma", "meningiomatumor": "meningioma",
    "notumor": "notumor", "notumour": "notumor", "normal": "notumor", "no": "notumor",
    "pituitary": "pituitary", "pituitarytumor": "pituitary",
}


def normalize_class(name: str) -> str | None:
    key = "".join(ch for ch in name.lower() if ch.isalnum())
    return _ALIASES.get(key)


def on_kaggle() -> bool:
    return Path("/kaggle/input").exists()


def on_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists() and not on_kaggle()


def project_root() -> Path:
    """Folder that contains `src/`."""
    return Path(__file__).resolve().parent.parent


def work_dir() -> Path:
    """Writable folder for processed images, checkpoints and results."""
    if on_kaggle():
        return Path("/kaggle/working")
    return project_root()


def find_dataset_root() -> Path:
    """Locate the raw dataset: $DATA_ROOT, then /kaggle/input, then download with kagglehub."""
    env = os.environ.get("DATA_ROOT")
    if env:
        return Path(env)
    if on_kaggle():
        # Kaggle mounts datasets under /kaggle/input/<slug> (newer images: /kaggle/input/datasets/<owner>/<slug>).
        for p in Path("/kaggle/input").rglob("Train"):
            if p.is_dir():
                return p.parent
    local = project_root() / "data" / "raw"
    if local.exists() and any(local.rglob("*.jpg")):
        return local
    import kagglehub  # downloads once, then cached in ~/.cache/kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_DATASET))
