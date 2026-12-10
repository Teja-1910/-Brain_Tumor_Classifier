"""Training loop: AdamW + warmup/cosine LR, mixed precision on GPU, early stopping on val macro-F1."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm.auto import tqdm


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017): FL = -(1 - p_t)^gamma * log(p_t).

    The factor (1 - p_t)^gamma shrinks the loss of images the model already classifies confidently, so training
    concentrates on hard, misclassified images, which are mostly from the rare classes."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def build_loss(name: str = "ce", class_weights: torch.Tensor | None = None,
               label_smoothing: float = 0.0, gamma: float = 2.0) -> nn.Module:
    """Loss factory: 'ce' (optionally class-weighted) or 'focal'."""
    if name == "ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma=gamma, weight=class_weights)
    raise ValueError(f"Unknown loss: {name}")


def mix_batch(x: torch.Tensor, y: torch.Tensor, mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0):
    """Mixup or CutMix (chosen 50/50 per batch). Returns mixed images, both label sets and the mixing weight lam.

    Mixup (Zhang et al., 2018) blends two images: lam * x_a + (1 - lam) * x_b.
    CutMix (Yun et al., 2019) pastes a rectangle of image b into image a; lam = share of image a that is left.
    The loss is lam * loss(y_a) + (1 - lam) * loss(y_b)."""
    perm = torch.randperm(x.size(0), device=x.device)
    if np.random.rand() < 0.5:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        return lam * x + (1 - lam) * x[perm], y, y[perm], lam
    lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
    h, w = x.shape[2:]
    ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
    x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
    x = x.clone()
    x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
    lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
    return x, y, y[perm], lam


def _cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, scaler=None, desc="",
              mix: bool = False, mix_prob: float = 1.0, ema=None):
    train = optimizer is not None
    model.train(train)
    use_amp = device.type == "cuda"
    fmt = torch.channels_last if use_amp else torch.contiguous_format
    total_loss, preds, targets = 0.0, [], []
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True, memory_format=fmt)
        y = y.to(device, non_blocking=True)
        mixed = train and mix and np.random.rand() < mix_prob
        if mixed:  # Mixup / CutMix on the training batch
            x, y_a, y_b, lam = mix_batch(x, y)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=use_amp):
            logits = model(x)
            if mixed:
                loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model, step=scheduler.last_epoch)  # warm-up: short average at first
        total_loss += loss.item() * len(y)
        preds.append(logits.argmax(1).cpu())
        targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return {
        "loss": total_loss / len(targets),
        "acc": float((preds == targets).mean()),
        "f1": float(f1_score(targets, preds, average="macro")),
    }


def fit(model, train_loader, val_loader, device, ckpt_path: str | Path, epochs: int = 25,
        lr: float = 2e-4, weight_decay: float = 1e-4, warmup_epochs: int = 1, patience: int = 6,
        criterion: nn.Module | None = None, max_steps_per_epoch: int | None = None,
        mix: bool = False, mix_prob: float = 1.0, ema_decay: float | None = None) -> list[dict]:
    """Train and keep the checkpoint with the best validation macro-F1. Returns per-epoch history.

    ema_decay: keep an exponential moving average of the weights (Polyak averaging, e.g. 0.999); the averaged model is
    the one validated and saved. It is smoother than the last weights and usually generalises better."""
    # channels_last speeds up convolutions with mixed precision on tensor-core GPUs such as the T4.
    model.to(device, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
    criterion = (criterion or build_loss("ce")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = len(train_loader) if max_steps_per_epoch is None else min(len(train_loader), max_steps_per_epoch)
    scheduler = _cosine_with_warmup(optimizer, warmup_epochs * steps, epochs * steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if max_steps_per_epoch is not None:  # smoke-test mode: truncate the epoch
        from itertools import islice
        class _Trunc:
            def __init__(self, dl, n): self.dl, self.n = dl, n
            def __iter__(self): return islice(iter(self.dl), self.n)
            def __len__(self): return min(len(self.dl), self.n)
        train_loader = _Trunc(train_loader, max_steps_per_epoch)

    ema = None
    if ema_decay:
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=ema_decay, use_warmup=True)
    eval_model = ema.module if ema is not None else model

    history, best_f1, bad_epochs = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scheduler, scaler, f"train {epoch}",
                       mix=mix, mix_prob=mix_prob, ema=ema)
        va = run_epoch(eval_model, val_loader, criterion, device, desc=f"val {epoch}")
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"], "train_f1": tr["f1"],
               "val_loss": va["loss"], "val_acc": va["acc"], "val_f1": va["f1"],
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        improved = va["f1"] > best_f1
        if improved:
            best_f1, bad_epochs = va["f1"], 0
            torch.save(eval_model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
        print(f"epoch {epoch:02d} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} f1 {va['f1']:.4f} | "
              f"{row['seconds']:.0f}s{'  *best*' if improved else ''}")
        if bad_epochs >= patience:
            print(f"early stopping (no val-F1 gain for {patience} epochs)")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return history


def class_weights_from_targets(targets: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights (n_samples / (n_classes * count)), for class-weighted CE."""
    counts = np.bincount(targets, minlength=num_classes).astype(float)
    return torch.tensor(len(targets) / (num_classes * counts), dtype=torch.float32)
