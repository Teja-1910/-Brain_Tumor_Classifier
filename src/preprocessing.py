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


# --------------------------------------------------------------------------- Task 1: our morphology
# Each operation works on the skull-stripped, cropped brain. Kernel sizes scale with the image so a
# 512 px and a 256 px slice are treated alike. CLAHE is applied afterwards in every Task 1 pipeline,
# exactly as in the base paper, so the ONLY difference from `base_paper` is the morphology step.
def _scaled_kernel(gray: np.ndarray, frac: float, minimum: int = 3) -> int:
    return max(minimum, int(round(min(gray.shape[:2]) * frac)) | 1)  # odd


def morph_open_close(gray: np.ndarray) -> np.ndarray:
    """Opening (erode->dilate) removes small bright specks/noise; closing (dilate->erode) fills small
    dark holes and gaps. Small kernel (~3-5 px at 512 px) so tumour structure is preserved."""
    k = _ellipse(_scaled_kernel(gray, 1 / 128))
    return cv2.morphologyEx(cv2.morphologyEx(gray, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def morph_tophat_contrast(gray: np.ndarray) -> np.ndarray:
    """Top-hat (image - opening) = small BRIGHT details; black-hat (closing - image) = small DARK details.
    image + top-hat - black-hat makes bright lesions brighter and dark structures darker (local contrast)."""
    k = _ellipse(_scaled_kernel(gray, 1 / 32, minimum=9))  # ~15 px at 512 px: lesion-sized structures
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    return cv2.subtract(cv2.add(gray, tophat), blackhat)  # saturating uint8 arithmetic


def morph_gradient_edges(gray: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Morphological gradient (dilation - erosion) = region boundaries. Adding it (weight alpha)
    sharpens tumour / tissue edges while keeping the original intensities."""
    k = _ellipse(_scaled_kernel(gray, 1 / 170))
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, k)
    return cv2.addWeighted(gray, 1.0, grad, alpha, 0)


def _skull_stripped(img: np.ndarray) -> np.ndarray:
    """Base-paper skull/artifact removal + crop (shared first step of every pipeline)."""
    gray = to_gray(img)
    mask = brain_mask(gray)
    return crop_to_mask(cv2.bitwise_and(gray, gray, mask=mask), mask)


def _make_pipeline(*ops: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    def pipeline(img: np.ndarray) -> np.ndarray:
        brain = _skull_stripped(img)
        for op in ops:
            brain = op(brain)
        return pad_to_square(clahe(brain))
    pipeline.__doc__ = "skull removal -> " + " -> ".join(op.__name__ for op in ops) + " -> CLAHE"
    return pipeline


# --------------------------------------------------------------------------- Task 2: our enhancement
# Applied to the skull-stripped brain BEFORE CLAHE, so each pipeline = base paper + one extra step.
def gamma_correction(gray: np.ndarray, gamma: float = 0.8) -> np.ndarray:
    """Power-law intensity mapping. gamma < 1 brightens dark/mid tones (dark tumour cores, oedema)."""
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def unsharp_mask(gray: np.ndarray, sigma: float = 2.0, amount: float = 1.0) -> np.ndarray:
    """image + amount * (image - blurred): sharpens edges and fine texture."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)


def denoise_bilateral(gray: np.ndarray) -> np.ndarray:
    """Edge-preserving smoothing: removes MRI noise without blurring tumour boundaries."""
    return cv2.bilateralFilter(gray, d=7, sigmaColor=40, sigmaSpace=7)


def denoise_nlm(gray: np.ndarray) -> np.ndarray:
    """Non-local means: averages similar patches across the image (stronger, slower denoising)."""
    return cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)


PIPELINES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "none": pipeline_none,
    "base_paper": pipeline_base_paper,
    # Task 1: morphology (ours)
    "ours_open_close": _make_pipeline(morph_open_close),
    "ours_tophat": _make_pipeline(morph_tophat_contrast),
    "ours_gradient": _make_pipeline(morph_gradient_edges),
    "ours_morph_combined": _make_pipeline(morph_open_close, morph_tophat_contrast, morph_gradient_edges),
    # Task 2: enhancement (ours), each followed by the base paper's CLAHE
    "ours_gamma_clahe": _make_pipeline(gamma_correction),
    "ours_unsharp_clahe": _make_pipeline(unsharp_mask),
    "ours_bilateral_clahe": _make_pipeline(denoise_bilateral),
    "ours_nlm_clahe": _make_pipeline(denoise_nlm),
}

PIPELINE_LABELS = {
    "base_paper": "Base: skull/artifact removal",
    "ours_open_close": "Ours: + opening/closing",
    "ours_tophat": "Ours: + top-hat/black-hat",
    "ours_gradient": "Ours: + morphological gradient",
    "ours_morph_combined": "Ours: all three combined",
    "ours_gamma_clahe": "Ours: gamma + CLAHE",
    "ours_unsharp_clahe": "Ours: unsharp masking + CLAHE",
    "ours_bilateral_clahe": "Ours: bilateral denoise + CLAHE",
    "ours_nlm_clahe": "Ours: NLM denoise + CLAHE",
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
                pipeline: str = "base_paper", size: int = 384, workers: int | None = None) -> Path:
    """Pre-process every image in `df` once and store it as <out_dir>/<md5>.png (skips existing)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(Path(data_root) / r, out_dir / f"{m}.png")
            for r, m in zip(df["relpath"], df["md5"]) if not (out_dir / f"{m}.png").exists()]
    if todo:
        import os
        with ThreadPoolExecutor(workers or max(4, 2 * (os.cpu_count() or 2))) as ex:
            list(tqdm(ex.map(lambda t: preprocess_file(t[0], t[1], pipeline, size), todo),
                      total=len(todo), desc=f"preprocess[{pipeline}]"))
    return out_dir
