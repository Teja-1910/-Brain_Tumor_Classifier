"""Image pre-processing pipelines.

`base_paper` reproduces Pilaoon et al. (IEEE 2025): morphological skull/artifact removal + CLAHE.
Our improved pipelines (Task 1: richer morphology, Task 2: gamma / unsharp / denoise + CLAHE)
will be added to PIPELINES so every experiment can switch pipelines by name.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


# --------------------------------------------------------------------------- building blocks
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _largest_component(binary: np.ndarray) -> np.ndarray | None:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def _filled_hull(component: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(cv2.findNonZero(component))
    out = np.zeros_like(component)
    cv2.fillConvexPoly(out, hull, 255)
    return out


def head_mask(gray: np.ndarray) -> np.ndarray:
    """Whole head (everything brighter than the background), used as a safe fallback."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr = max(5, int(0.25 * cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]))
    comp = _largest_component((blur > thr).astype(np.uint8) * 255)
    return np.full_like(gray, 255) if comp is None else _filled_hull(comp)


def brain_mask(gray: np.ndarray, min_brain_to_head: float = 0.3) -> np.ndarray:
    """Base-paper style morphological skull / artifact removal.

    Otsu threshold -> opening (removes text labels, small artifacts) -> erosion (detaches the
    skull ring from the brain) -> largest connected component (= brain) -> convex hull (keeps darker
    cortex / tumour cores that Otsu misses on T1 images). If the brain found is implausibly small
    compared with the head (segmentation failed, e.g. sagittal/coronal slices), the head mask is
    used instead, so no brain tissue is thrown away. Kernel sizes scale with image size.
    """
    h, w = gray.shape
    k = max(3, int(round(min(h, w) / 64)) | 1)  # odd kernel, ~8 px at 512 px
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, _ellipse(k))
    eroded = cv2.erode(th, _ellipse(k), iterations=2)

    head = head_mask(gray)
    comp = _largest_component(eroded)
    if comp is None:
        return head
    brain = cv2.bitwise_and(_filled_hull(comp), head)
    if brain.sum() < min_brain_to_head * head.sum():
        return head
    return brain


def crop_to_mask(img: np.ndarray, mask: np.ndarray, margin: int = 4) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return img
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, img.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, img.shape[1])
    return img[y0:y1, x0:x1]


def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=0)


def clahe(gray: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


# --------------------------------------------------------------------------- pipelines
def pipeline_none(img: np.ndarray) -> np.ndarray:
    """Grayscale only (no enhancement) - the 'raw' reference."""
    return pad_to_square(to_gray(img))


def pipeline_base_paper(img: np.ndarray) -> np.ndarray:
    """Pilaoon et al.: morphological skull/artifact removal -> crop -> CLAHE."""
    gray = to_gray(img)
    mask = brain_mask(gray)
    brain = cv2.bitwise_and(gray, gray, mask=mask)
    brain = crop_to_mask(brain, mask)
    return pad_to_square(clahe(brain))


PIPELINES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "none": pipeline_none,
    "base_paper": pipeline_base_paper,
    # Task 1 / Task 2 pipelines ("ours_morph", "ours_enhance", ...) get registered here.
}


# --------------------------------------------------------------------------- caching
def preprocess_file(src: Path, dst: Path, pipeline: str, size: int) -> None:
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Unreadable image: {src}")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = PIPELINES[pipeline](img)
    out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), out)


def cache_split(df: pd.DataFrame, data_root: str | Path, out_dir: str | Path,
                pipeline: str = "base_paper", size: int = 384, workers: int = 8) -> Path:
    """Pre-process every image in `df` once and store it as <out_dir>/<md5>.png (skips existing)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(Path(data_root) / r, out_dir / f"{m}.png")
            for r, m in zip(df["relpath"], df["md5"]) if not (out_dir / f"{m}.png").exists()]
    if todo:
        with ThreadPoolExecutor(workers) as ex:
            list(tqdm(ex.map(lambda t: preprocess_file(t[0], t[1], pipeline, size), todo),
                      total=len(todo), desc=f"preprocess[{pipeline}]"))
    return out_dir
