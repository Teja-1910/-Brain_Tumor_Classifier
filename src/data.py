"""Dataset discovery, de-duplication, the fixed train/val/test split, and PyTorch datasets.

Split protocol (identical for every experiment, so all results are comparable):
  * test  = the dataset's official `test` folder (512 images, nearly balanced), de-duplicated.
  * train/val = the official `Train` folder, de-duplicated, with every image that is an
    exact or near duplicate of a test image removed (prevents train->test leakage),
    then a stratified 85/15 train/val split.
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


def _near_duplicate_mask(train_hashes: np.ndarray, test_hashes: np.ndarray, max_dist: int) -> np.ndarray:
    """True for each train hash within `max_dist` bits of any test hash."""
    mask = np.zeros(len(train_hashes), dtype=bool)
    t = test_hashes.astype(np.uint64)
    for i in range(0, len(train_hashes), 2048):
        chunk = train_hashes[i:i + 2048].astype(np.uint64)[:, None]
        dist = _popcount(chunk ^ t[None, :])
        mask[i:i + 2048] = (dist <= max_dist).any(axis=1)
    return mask


def clean_dataset(df: pd.DataFrame, near_dup_bits: int = 2) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicates and anything in train that also appears (near-)identically in test."""
    report = {"files_found": len(df)}

    conflicts = df.groupby("md5")["label"].nunique()
    conflict_md5 = set(conflicts[conflicts > 1].index)
    report["label_conflict_images_dropped"] = int(df["md5"].isin(conflict_md5).sum())
    df = df[~df["md5"].isin(conflict_md5)]

    test = df[df.source == "test"].drop_duplicates("md5")
    train = df[df.source == "train"].drop_duplicates("md5")
    report["exact_duplicates_dropped"] = report["files_found"] - report["label_conflict_images_dropped"] - len(test) - len(train)

    exact_leak = train["md5"].isin(set(test["md5"]))
    near_leak = _near_duplicate_mask(train["dhash"].to_numpy(), test["dhash"].to_numpy(), near_dup_bits)
    report["train_exact_copies_of_test_dropped"] = int(exact_leak.sum())
    report["train_near_copies_of_test_dropped"] = int((near_leak & ~exact_leak.to_numpy()).sum())
    train = train[~(exact_leak.to_numpy() | near_leak)]

    out = pd.concat([train, test], ignore_index=True)
    report["images_kept"] = len(out)
    return out, report


# --------------------------------------------------------------------------- splits
def make_splits(df: pd.DataFrame, val_frac: float = 0.15, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Return {'train_imbalanced', 'train_balanced', 'val', 'test'} from a cleaned dataframe."""
    pool = df[df.source == "train"].reset_index(drop=True)
    test = df[df.source == "test"].reset_index(drop=True)
    train, val = train_test_split(pool, test_size=val_frac, stratify=pool["y"], random_state=seed)
    n_min = train["label"].value_counts().min()
    balanced = train.groupby("label").sample(n=n_min, random_state=seed).reset_index(drop=True)
    return {
        "train_imbalanced": train.reset_index(drop=True),
        "train_balanced": balanced,
        "val": val.reset_index(drop=True),
        "test": test,
    }


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d[["relpath", "label", "y", "md5"]].to_csv(out_dir / f"{name}.csv", index=False)


def load_splits(split_dir: str | Path) -> dict[str, pd.DataFrame]:
    split_dir = Path(split_dir)
    return {p.stem: pd.read_csv(p) for p in sorted(split_dir.glob("*.csv"))}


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
def build_transforms(img_size: int, mean, std, train: bool, augment: str = "base_paper"):
    """Albumentations pipelines. `base_paper` = rotation/flip/zoom/shift/brightness as in Pilaoon et al."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    ops = [A.Resize(img_size, img_size)]
    if train and augment == "base_paper":
        ops += [
            A.HorizontalFlip(p=0.5),
            A.Affine(rotate=(-15, 15), scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), p=0.7),
            A.RandomBrightnessContrast(0.1, 0.1, p=0.5),
        ]
    ops += [A.Normalize(mean=mean, std=std), ToTensorV2()]
    return A.Compose(ops)
