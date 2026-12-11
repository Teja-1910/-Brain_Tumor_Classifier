"""Dataset discovery, de-duplication, the fixed train/val/test split, and PyTorch datasets.

Split protocol (identical for every experiment, so all results are comparable):
  * all images (the dataset's Train and test folders together) are de-duplicated: exact copies (MD5)
    are dropped, and near copies (difference-hash <= 2 bits apart) are grouped so a group always
    lands in ONE split (otherwise the same scan could be in train and test = leakage).
  * stratified 70 / 15 / 15 train / val / test split of those groups, fixed seed 42.
  * "imbalanced" variant = that train split as is.
  * "balanced"  variant = that train split undersampled to the size of its smallest class.
  val and test are the same for both variants.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .config import CLASSES, CLASS_TO_IDX, SEED, normalize_class

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- discovery
def _dhash(path: Path, size: int = 8) -> int:
    """64-bit difference hash: robust to resizing / re-compression, used for near-duplicates."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (img[:, 1:] > img[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def discover_images(root: str | Path) -> pd.DataFrame:
    """One row per image file: relpath, label, source split (train/test), md5, dhash."""
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXTS or not p.is_file():
            continue
        rel = p.relative_to(root)
        cls = next((normalize_class(part) for part in reversed(rel.parts[:-1]) if normalize_class(part)), None)
        if cls is None:
            continue
        source = "test" if any(part.lower() == "test" for part in rel.parts) else "train"
        rows.append({
            "relpath": rel.as_posix(),
            "label": cls,
            "y": CLASS_TO_IDX[cls],
            "source": source,
            "md5": hashlib.md5(p.read_bytes()).hexdigest(),
            "dhash": _dhash(p),
        })
    if not rows:
        raise FileNotFoundError(f"No class-labelled images found under {root}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- cleaning
def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(x)
    bytes_ = x.view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(bytes_, axis=-1).sum(-1)


def _near_duplicate_groups(hashes: np.ndarray, max_dist: int) -> np.ndarray:
    """Group id per image: images whose hashes are within `max_dist` bits are linked (union-find)."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = hashes.astype(np.uint64)
    for i in range(0, n, 1024):
        dist = _popcount(h[i:i + 1024, None] ^ h[None, :])
        for a, b in zip(*np.nonzero(dist <= max_dist)):
            ra, rb = find(i + a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def clean_dataset(df: pd.DataFrame, near_dup_bits: int = 2) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates and label conflicts; tag near-duplicate groups (column `group`)."""
    report = {"files_found": len(df),
              "class_counts_raw": {c: int(n) for c, n in df["label"].value_counts().reindex(CLASSES).items()}}

    conflicts = df.groupby("md5")["label"].nunique()
    conflict_md5 = set(conflicts[conflicts > 1].index)
    report["label_conflict_images_dropped"] = int(df["md5"].isin(conflict_md5).sum())
    df = df[~df["md5"].isin(conflict_md5)]

    before = len(df)
    df = df.drop_duplicates("md5").reset_index(drop=True)
    report["exact_duplicates_dropped"] = before - len(df)

    df["group"] = _near_duplicate_groups(df["dhash"].to_numpy(), near_dup_bits)
    mixed = df.groupby("group")["label"].nunique()
    mixed = set(mixed[mixed > 1].index)  # near-identical images with different labels: unreliable
    report["near_duplicate_label_conflicts_dropped"] = int(df["group"].isin(mixed).sum())
    df = df[~df["group"].isin(mixed)].reset_index(drop=True)
    sizes = df["group"].value_counts()
    report["near_duplicate_groups"] = int((sizes > 1).sum())
    report["images_in_near_duplicate_groups"] = int(sizes[sizes > 1].sum())

    report["images_kept"] = len(df)
    report["class_counts_clean"] = {c: int(n) for c, n in df["label"].value_counts().reindex(CLASSES).items()}
    counts = df["label"].value_counts()
    report["imbalance_ratio_max_to_min"] = round(float(counts.max() / counts.min()), 2)
    return df, report


# --------------------------------------------------------------------------- splits
def make_splits(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15,
                seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 split of near-duplicate *groups* (a group never spans two splits).

    Returns {'train_imbalanced', 'train_balanced', 'val', 'test'}.
    """
    groups = df.groupby("group")["y"].first()
    g_train, g_rest = train_test_split(groups.index, test_size=val_frac + test_frac, stratify=groups.values,
                                       random_state=seed)
    g_val, g_test = train_test_split(g_rest, test_size=test_frac / (val_frac + test_frac),
                                     stratify=groups.loc[g_rest].values, random_state=seed)
    pick = lambda g: df[df["group"].isin(set(g))].reset_index(drop=True)
    train, val, test = pick(g_train), pick(g_val), pick(g_test)
    n_min = train["label"].value_counts().min()
    balanced = train.groupby("label").sample(n=n_min, random_state=seed).reset_index(drop=True)
    return {"train_imbalanced": train, "train_balanced": balanced, "val": val, "test": test}


# split key -> CSV file name (train.csv / val.csv / test.csv as delivered, plus the balanced variant)
SPLIT_FILES = {"train_imbalanced": "train.csv", "train_balanced": "train_balanced.csv",
               "val": "val.csv", "test": "test.csv"}


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d[["relpath", "label", "y", "md5"]].to_csv(out_dir / SPLIT_FILES[name], index=False)


def load_splits(split_dir: str | Path) -> dict[str, pd.DataFrame]:
    split_dir = Path(split_dir)
    return {k: pd.read_csv(split_dir / f) for k, f in SPLIT_FILES.items()}


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    table = pd.DataFrame({k: v["label"].value_counts() for k, v in splits.items()}).reindex(CLASSES).fillna(0).astype(int)
    table.loc["total"] = table.sum()
    return table


# --------------------------------------------------------------------------- torch dataset
class MRIDataset(Dataset):
    """Reads pre-processed images named <md5>.png from `image_dir` (see preprocessing.cache_split)."""

    def __init__(self, df: pd.DataFrame, image_dir: str | Path, transform=None):
        self.paths = [Path(image_dir) / f"{m}.png" for m in df["md5"]]
        self.targets = df["y"].to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(str(self.paths[i]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.paths[i])
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, torch.tensor(self.targets[i], dtype=torch.long)


# --------------------------------------------------------------------------- transforms
ADVANCED_AUGMENTATIONS = ("randaugment", "trivialaugment", "augmix")
CLASSICAL_AUGMENTATIONS = ("base_paper", "classical_erasing")


class _TorchvisionAugment:
    """Learned / randomised augmentation policies for deep networks (torchvision), on top of a random resized crop.

    randaugment    (Cubuk et al., 2020): 2 random operations from 14 (rotate, shear, contrast, equalize, ...) per image
    trivialaugment (Muller & Hutter, 2021): 1 random operation with a random strength per image, no tuning needed
    augmix         (Hendrycks et al., 2020): several augmentation chains mixed together, keeps the image realistic
    random_erasing (Zhong et al., 2020): hides a random rectangle, so the model cannot rely on one small region
    The batch-level CutMix / Mixup is applied in the training loop (train.mix_batch)."""

    def __init__(self, img_size: int, mean, std, policy: str, random_erasing: float = 0.25):
        import torch
        from torchvision.transforms import v2 as T

        auto = {"randaugment": lambda: T.RandAugment(num_ops=2, magnitude=9),
                "trivialaugment": T.TrivialAugmentWide, "augmix": lambda: T.AugMix(severity=3)}[policy]()
        self.tf = T.Compose([
            T.ToImage(),
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.RandomHorizontalFlip(),
            auto,
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=list(mean), std=list(std)),
            T.RandomErasing(p=random_erasing, value=0),
        ])

    def __call__(self, image):
        return {"image": self.tf(image).as_subclass(__import__("torch").Tensor)}


def build_transforms(img_size: int, mean, std, train: bool, augment: str = "base_paper"):
    """`base_paper` = rotation/flip/zoom/shift/brightness as in Pilaoon et al. (Albumentations).
    `randaugment` / `trivialaugment` / `augmix` = advanced deep-learning augmentation (see _TorchvisionAugment)."""
    if train and augment in ADVANCED_AUGMENTATIONS:
        return _TorchvisionAugment(img_size, mean, std, augment)
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    ops = [A.Resize(img_size, img_size)]
    if train and augment in CLASSICAL_AUGMENTATIONS:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.Affine(rotate=(-15, 15), scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), p=0.7),
            A.RandomBrightnessContrast(0.1, 0.1, p=0.5),
        ]
    if train and augment == "classical_erasing":
        # random erasing (Zhong et al., 2020): one black rectangle (10-30 % of each side) in a quarter of the images,
        # so the model cannot rely on one small region; lighter than the randomised policies, which hurt on this data
        ops += [A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(0.1, 0.3), hole_width_range=(0.1, 0.3),
                                fill=0, p=0.25)]
    ops += [A.Normalize(mean=mean, std=std), ToTensorV2()]
    return A.Compose(ops)
