"""Test-set evaluation: accuracy, precision, sensitivity, specificity, macro-F1, AUC, confusion matrix."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from .config import CLASSES


@torch.no_grad()
def predict(model, loader, device, tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities for every image. tta=True: test-time augmentation, the probabilities of the image and of
    its left-right mirror are averaged (the training used horizontal flips, so both views are equally valid)."""
    model.eval().to(device)
    probs, targets = [], []
    for x, y in loader:
        fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
        x = x.to(device, memory_format=fmt)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = torch.softmax(model(x).float(), 1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(x, dims=[3])).float(), 1)) / 2
        probs.append(p.cpu())
        targets.append(y)
    return torch.cat(targets).numpy(), torch.cat(probs).numpy()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, classes=CLASSES) -> dict:
    k = len(classes)
    y_pred = probs.argmax(1)
    cm = confusion_matrix(y_true, y_pred, labels=range(k))
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    spec = tn / np.maximum(tn + fp, 1)
    try:
        auc_per = roc_auc_score(np.eye(k)[y_true], probs, average=None)
        auc_macro = float(np.mean(auc_per))
    except ValueError:  # a class missing from y_true (only in tiny smoke tests)
        auc_per, auc_macro = [float("nan")] * k, float("nan")

    prec = precision_score(y_true, y_pred, labels=range(k), average=None, zero_division=0)
    sens = recall_score(y_true, y_pred, labels=range(k), average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=range(k), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(prec.mean()),
        "sensitivity_macro": float(sens.mean()),
        "specificity_macro": float(spec.mean()),
        "f1_macro": float(f1.mean()),
        "auc_macro_ovr": auc_macro,
        "per_class": {c: {"precision": float(prec[i]), "sensitivity": float(sens[i]),
                          "specificity": float(spec[i]), "f1": float(f1[i]),
                          "auc": float(auc_per[i]), "support": int(cm[i].sum())}
                      for i, c in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
    }


def per_class_table(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(metrics["per_class"]).T.round(4)


# --------------------------------------------------------------------------- plots
def plot_confusion_matrix(cm, path=None, classes=CLASSES, title="Confusion matrix"):
    cm = np.asarray(cm)
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.1%}", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_roc(y_true, probs, path=None, classes=CLASSES, title="ROC (one-vs-rest)"):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    onehot = np.eye(len(classes))[y_true]
    for i, c in enumerate(classes):
        if onehot[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(onehot[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=f"{c} (AUC {roc_auc_score(onehot[:, i], probs[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_history(history: list[dict], path=None, title="Training curves"):
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(h.epoch, h.train_loss, label="train")
    axes[0].plot(h.epoch, h.val_loss, label="val")
    axes[0].set_title("Loss")
    axes[1].plot(h.epoch, h.train_acc, label="train acc")
    axes[1].plot(h.epoch, h.val_acc, label="val acc")
    axes[1].plot(h.epoch, h.val_f1, label="val macro-F1", ls="--")
    axes[1].set_title("Accuracy / F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


# --------------------------------------------------------------------------- results log
SUMMARY_KEYS = ["accuracy", "precision_macro", "sensitivity_macro", "specificity_macro", "f1_macro", "auc_macro_ovr"]


def append_result(csv_path: str | Path, experiment: dict, metrics: dict) -> pd.DataFrame:
    """Append one experiment row to the shared results table used for every 'base vs ours' comparison."""
    csv_path = Path(csv_path)
    row = {**experiment, **{k: round(metrics[k], 4) for k in SUMMARY_KEYS},
           **{f"sensitivity_{c}": round(v["sensitivity"], 4) for c, v in metrics.get("per_class", {}).items()}}
    df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    if not df.empty and "run_id" in df:
        df = df[df.run_id != row["run_id"]]  # re-running an experiment replaces its row
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df
