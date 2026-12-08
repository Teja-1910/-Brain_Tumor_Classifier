"""Demo: classify a brain MRI with a trained model and show where the model looked (Grad-CAM).

    python app.py                      # opens http://127.0.0.1:7860 in the browser
    python app.py --results results_smoke   # use another results folder

Needs trained models in results/checkpoints/*.pth (see scripts/download_models.py) with their
results/metrics/*_metrics.json. Runs on a normal CPU; a prediction takes about a second.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.config import CLASSES
from src.inference import Predictor, find_checkpoints
from src.utils import load_json

ROOT = Path(__file__).resolve().parent
MODEL_NAMES = {"inceptionv3": "InceptionV3", "convnextv2_tiny": "ConvNeXt V2-Tiny", "swinv2_tiny": "Swin V2-Tiny",
               "dinov3_vitb16": "DINOv3 ViT-B/16", "dinov3_convnext_tiny": "DINOv3 ConvNeXt-T"}
CLASS_NAMES = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumor", "pituitary": "Pituitary"}


def describe(results: Path, tag: str) -> tuple[str, dict]:
    rec = load_json(results / "metrics" / f"{tag}_metrics.json")
    job, m = rec["job"], rec["metrics"]
    label = (f"{MODEL_NAMES.get(job['model'], job['model'])} · {job['variant']} training set · {job['balancing']}"
             f" · test accuracy {m['accuracy']:.1%}")
    return label, rec


def build_app(results: Path):
    import gradio as gr

    ckpts = find_checkpoints(results)
    if not ckpts:
        raise SystemExit(f"No trained models found in {results / 'checkpoints'}. "
                         f"Run: python scripts/download_models.py")
    labels = {}
    for tag in ckpts:
        label, _ = describe(results, tag)
        labels[label] = tag
    # default: the base-paper baseline trained on the imbalanced set, if present
    default = next((l for l, t in labels.items() if t.startswith("baseline_") and t.endswith("_imbalanced")), next(iter(labels)))

    @lru_cache(maxsize=4)
    def predictor(tag: str) -> Predictor:
        return Predictor.from_checkpoint(ckpts[tag])

    def run(image, model_label, show_cam):
        if image is None:
            return None, None, None, "Upload an MRI image or click an example."
        tag = labels[model_label]
        pred = predictor(tag)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
        probs, gray = pred.predict(bgr)
        top = max(probs, key=probs.get)
        cam = pred.gradcam(gray, CLASSES.index(top)) if show_cam else None
        _, rec = describe(results, tag)
        m = rec["metrics"]
        info = (f"**Prediction: {CLASS_NAMES[top]}** ({probs[top]:.1%} confidence)\n\n"
                f"Model: {MODEL_NAMES.get(pred.model_key, pred.model_key)}, preprocessing `{pred.pipeline}`, "
                f"trained on the {rec['job']['variant']} set ({rec.get('train_images', '?')} images).  \n"
                f"Its scores on the {int(np.sum(m['confusion_matrix'])):,}-image test set: accuracy {m['accuracy']:.2%}, macro-F1 {m['f1_macro']:.4f}, "
                f"AUC {m['auc_macro_ovr']:.4f}.")
        return {CLASS_NAMES[c]: p for c, p in probs.items()}, gray, cam, info

    examples = sorted(p for p in (ROOT / "examples").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    with gr.Blocks(title="Brain Tumor MRI Classifier") as demo:
        gr.Markdown("# Brain Tumor MRI Classifier\n"
                    "Glioma · Meningioma · Pituitary · No tumor. Capstone A6-14, Mohan Babu University.  \n"
                    "_Research demo for a student project: not a medical device and not for diagnosis._")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label="MRI image", type="numpy", image_mode="RGB", height=320)
                model = gr.Dropdown(list(labels), value=default, label="Trained model")
                show_cam = gr.Checkbox(value=True, label="Show Grad-CAM heatmap (where the model looked)")
                btn = gr.Button("Classify", variant="primary")
                if examples:
                    gr.Examples([[str(p)] for p in examples], inputs=[image], label="Example test images")
            with gr.Column(scale=1):
                out_label = gr.Label(num_top_classes=4, label="Prediction")
                out_info = gr.Markdown()
                with gr.Row():
                    out_pre = gr.Image(label="Model input (skull removed + CLAHE)", height=260)
                    out_cam = gr.Image(label="Grad-CAM", height=260)
        btn.click(run, [image, model, show_cam], [out_label, out_pre, out_cam, out_info])
        image.upload(run, [image, model, show_cam], [out_label, out_pre, out_cam, out_info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results", help="results folder with checkpoints/ and metrics/")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public link")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    args = ap.parse_args()
    build_app(ROOT / args.results).launch(server_port=args.port, share=args.share, inbrowser=not args.no_browser)
