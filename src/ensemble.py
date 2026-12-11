"""Validation-weighted ensemble of the final networks (no test-set tuning).

Each final run saved the class probabilities of the validation and test images. The ensemble averages the probabilities
of every seed of a model, then mixes the models with weight w (ConvNeXt V2) and 1 - w (DINOv3). The weight is chosen on
the VALIDATION set only (best macro-F1, ties broken by the lower log-loss); the test set is then scored once with it.

    python -m src.ensemble METRICS_DIR        # prints the tables and writes ensemble_val_weighted.json there
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, log_loss

from .evaluate import compute_metrics

MODELS = ["convnextv2_tiny_384", "dinov3_vitb16"]
SEED_SUFFIX = {42: "", 1: "_s1", 2: "_s2"}
WEIGHTS = np.round(np.linspace(0, 1, 11), 2)


def tag(model: str, variant: str, seed: int) -> str:
    cw = "_cw" if variant == "imbalanced" else ""
    return f"final_{model}_ours_unsharp_clahe_{variant}{cw}_classical_erasing{SEED_SUFFIX[seed]}"


def seed_average(met: Path, model: str, variant: str, split: str, seeds=(42, 1, 2)) -> np.ndarray:
    return np.mean([np.load(met / f"{tag(model, variant, s)}_{split}_probs.npy") for s in seeds], axis=0)


def choose_weight(p_val: dict, y_val: np.ndarray) -> tuple[float, list[dict]]:
    """Weight of the first model, chosen on the validation set."""
    rows = []
    for w in WEIGHTS:
        p = w * p_val[MODELS[0]] + (1 - w) * p_val[MODELS[1]]
        rows.append({"w": float(w), "val_f1": f1_score(y_val, p.argmax(1), average="macro"),
                     "val_acc": float((p.argmax(1) == y_val).mean()), "val_logloss": log_loss(y_val, p / p.sum(1, keepdims=True), labels=range(4))})
    best = max(rows, key=lambda r: (round(r["val_f1"], 6), -r["val_logloss"]))
    return best["w"], rows


def run(met: Path, out_dir: Path, variants=("imbalanced", "balanced")) -> dict:
    out = {}
    for v in variants:
        y_val = np.load(met / f"{tag(MODELS[0], v, 42)}_val_labels.npy")
        y_test = np.load(met / f"{tag(MODELS[0], v, 42)}_test_labels.npy")
        p_val = {m: seed_average(met, m, v, "val") for m in MODELS}
        p_test = {m: seed_average(met, m, v, "test") for m in MODELS}
        w, grid = choose_weight(p_val, y_val)
        probs = w * p_test[MODELS[0]] + (1 - w) * p_test[MODELS[1]]
        m = compute_metrics(y_test, probs)
        out[v] = {"weight_convnext": w, "weight_dinov3": round(1 - w, 2), "validation_grid": grid,
                  "test": {k: m[k] for k in ["accuracy", "precision_macro", "sensitivity_macro", "specificity_macro",
                                             "f1_macro", "auc_macro_ovr"]},
                  "test_errors": int((probs.argmax(1) != y_test).sum()), "confusion_matrix": m["confusion_matrix"]}
        np.save(out_dir / f"ensemble_val_weighted_{v}_test_probs.npy", probs)
    return out


def main(met_dir: str | Path | None = None, out_dir: str | Path | None = None) -> dict:
    """met_dir: folder with the saved probabilities (default: found under /kaggle/input); out_dir: where to write."""
    met = Path(met_dir) if met_dir else next(p.parent for p in Path("/kaggle/input").rglob("*_val_probs.npy"))
    out_dir = Path(out_dir) if out_dir else (met if met_dir else Path.cwd())
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run(met, out_dir)
    for v, r in res.items():
        t = r["test"]
        print(f"{v}: weight ConvNeXt V2 {r['weight_convnext']:.1f} / DINOv3 {r['weight_dinov3']:.1f} (chosen on validation)")
        print("   test: " + " | ".join(f"{k} {t[k]:.4f}" for k in t) + f" | errors {r['test_errors']}")
    (out_dir / "ensemble_val_weighted.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({v: {"w": r["weight_convnext"], **r["test"], "errors": r["test_errors"]} for v, r in res.items()}))
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
