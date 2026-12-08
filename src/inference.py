"""Prediction on new MRI images with a trained checkpoint, plus a Grad-CAM heatmap.

Preprocessing is identical to training: the run's pipeline (e.g. base_paper = skull removal + CLAHE),
resize to the 384 px cache size, then the model's own resize + ImageNet normalisation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import CLASSES
from .data import build_transforms
from .models import build_model
from .preprocessing import PIPELINES
from .utils import load_json

CACHE_SIZE = 384  # the size images were cached at during training


@dataclass
class Predictor:
    name: str
    model: torch.nn.Module
    model_key: str
    pipeline: str
    transform: object
    device: torch.device

    @classmethod
    def from_checkpoint(cls, ckpt: str | Path, metrics_json: str | Path | None = None,
                        device: str | None = None) -> "Predictor":
        """Build the model described by the run's metrics JSON and load its weights."""
        ckpt = Path(ckpt)
        metrics_json = Path(metrics_json) if metrics_json else ckpt.parent.parent / "metrics" / f"{ckpt.stem}_metrics.json"
        job = load_json(metrics_json)["job"]
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model, dcfg = build_model(job["model"], pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval().to(dev)
        tf = build_transforms(dcfg["img_size"], dcfg["mean"], dcfg["std"], train=False)
        return cls(ckpt.stem, model, job["model"], job["pipeline"], tf, dev)

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """Raw image (BGR/gray, any size) -> the grayscale image the model was trained on."""
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        out = PIPELINES[self.pipeline](img)
        return cv2.resize(out, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)

    def _tensor(self, gray: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return self.transform(image=rgb)["image"].unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, img: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        """Returns ({class: probability}, preprocessed grayscale image)."""
        gray = self.preprocess(img)
        probs = torch.softmax(self.model(self._tensor(gray)).float(), 1)[0].cpu().numpy()
        return {c: float(p) for c, p in zip(CLASSES, probs)}, gray

    def _target_layer(self):
        m = self.model
        if hasattr(m, "Mixed_7c"):          # InceptionV3
            return m.Mixed_7c
        if hasattr(m, "stages"):            # ConvNeXt / ConvNeXt V2
            return m.stages[-1]
        if hasattr(m, "layers"):            # Swin
            return m.layers[-1]
        raise ValueError(f"No Grad-CAM layer known for {self.model_key}")

    def gradcam(self, gray: np.ndarray, class_idx: int | None = None) -> np.ndarray:
        """Heatmap of the regions that drove the prediction, overlaid on the model input (RGB uint8)."""
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        x = self._tensor(gray)
        targets = None if class_idx is None else [ClassifierOutputTarget(class_idx)]
        with GradCAM(model=self.model, target_layers=[self._target_layer()]) as cam:
            heat = cam(input_tensor=x, targets=targets)[0]
        size = x.shape[-1]
        base = cv2.cvtColor(cv2.resize(gray, (size, size)), cv2.COLOR_GRAY2RGB).astype(np.float32) / 255
        return show_cam_on_image(base, heat, use_rgb=True)


def find_checkpoints(results_dir: str | Path) -> dict[str, Path]:
    """{run tag: checkpoint path} for every trained model that has its metrics JSON next to it."""
    results_dir = Path(results_dir)
    return {p.stem: p for p in sorted((results_dir / "checkpoints").glob("*.pth"))
            if (results_dir / "metrics" / f"{p.stem}_metrics.json").exists()}
