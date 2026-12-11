"""One training + test-set evaluation run, and a launcher that spreads runs over every GPU.

Notebooks build a list of *jobs* (plain dicts, see `make_job`) and call `run_jobs(jobs, ...)`:
  * 2+ GPUs (Kaggle "GPU T4 x2"): one worker process per GPU, each takes every n-th job, so two
    trainings run at the same time. Results are identical to running them one after another.
  * 1 GPU / CPU: jobs run one after another inside the notebook.
Every run saves results/checkpoints/<tag>.pth (best model) and results/metrics/<tag>_history.csv,
<tag>_metrics.json, <tag>_test_probs.npy, <tag>_test_labels.npy, and appends one row to the shared results/results.csv,
so the notebook can draw all charts afterwards from files.

Worker entry point (used by the launcher):  python -m src.experiment JOBS.json --worker i --n-workers n
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def make_job(*, task: str, model: str, pipeline: str, variant: str, img_dir: str | Path, out_dir: str | Path,
             split_dir: str | Path, balancing: str = "augmentation only", epochs: int = 25, batch_size: int = 32,
             lr: float = 2e-4, weight_decay: float = 1e-4, patience: int = 6, smoke: bool = False,
             class_weights: bool = False, loss: str = "ce", sampler: bool = False, mix: bool = False,
             smote: bool = False, backbone_ckpt: str | Path | None = None, seed: int = 42,
             augment: str = "base_paper", ema_decay: float | None = None, label_smoothing: float = 0.0,
             mix_prob: float = 1.0, tta: bool = False, drop_path_rate: float | None = None) -> dict:
    """Balancing options (base paper = augmentation only, the default):
    class_weights: inverse-frequency weighted cross-entropy      loss="focal": focal loss (gamma 2)
    sampler: class-balanced WeightedRandomSampler                mix: Mixup / CutMix on every training batch
    smote: SMOTE on CNN features of the trained model `backbone_ckpt`, then the final layer is retrained.
    Training recipe (defaults = the baseline): augment ('base_paper' or an advanced policy, see data.build_transforms),
    ema_decay (weight averaging), label_smoothing, mix_prob (share of batches with Mixup/CutMix), tta (test-time
    flip averaging), drop_path_rate (stochastic depth), seed (repeat a run with another random seed)."""
    names = [n for n, on in [("class-weighted CE", class_weights), ("focal loss", loss == "focal"),
                             ("weighted sampler", sampler), ("Mixup/CutMix", mix),
                             ("SMOTE on CNN features", smote)] if on]
    if names and balancing == "augmentation only":
        balancing = " + ".join(names)
    suffix = "".join(s for s, on in [("|cw", class_weights), ("|focal", loss == "focal"), ("|sampler", sampler),
                                      ("|mix", mix), ("|smote", smote)] if on)
    if augment != "base_paper":
        suffix += f"|{augment}"
    if seed != 42:
        suffix += f"|s{seed}"
    run_id = f"{task}|{model}|{pipeline}|{variant}" + suffix
    return {"run_id": run_id, "tag": run_id.replace("|", "_"), "task": task, "model": model,
            "pipeline": pipeline, "variant": variant, "balancing": balancing, "class_weights": class_weights,
            "loss": loss, "sampler": sampler, "mix": mix, "smote": smote,
            "backbone_ckpt": str(backbone_ckpt) if backbone_ckpt else None,
            "img_dir": str(img_dir),
            "out_dir": str(out_dir), "split_dir": str(split_dir), "epochs": epochs, "batch_size": batch_size,
            "lr": lr, "weight_decay": weight_decay, "patience": patience, "smoke": smoke, "seed": seed,
            "augment": augment, "ema_decay": ema_decay, "label_smoothing": label_smoothing, "mix_prob": mix_prob,
            "tta": tta, "drop_path_rate": drop_path_rate}


def smoke_subset(splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """A handful of images per class, for the CPU code check (SMOKE_TEST=1)."""
    def few(d, n):
        return d.groupby("label").head(n).reset_index(drop=True)
    return {k: few(v, 6 if k.startswith("train") else 3) for k, v in splits.items()}


def load_job_splits(job: dict) -> dict[str, pd.DataFrame]:
    from .data import load_splits
    splits = load_splits(job["split_dir"])
    return smoke_subset(splits) if job["smoke"] else splits


def run_experiment(job: dict, results_csv: str | Path, num_workers: int | None = None) -> dict:
    """Train with early stopping on val macro-F1, evaluate the best checkpoint on the test set, save everything."""
    import torch
    from torch.utils.data import DataLoader

    from .config import SEED
    from .data import MRIDataset, build_transforms
    from .evaluate import append_result, compute_metrics, predict
    from .models import build_model, count_params
    from .config import CLASSES, NUM_CLASSES
    from .train import build_loss, class_weights_from_targets, fit
    from .utils import get_device, save_json, seed_everything

    seed_everything(job.get("seed", SEED))
    device = get_device()
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 4
    out = Path(job["out_dir"])  # the results/ folder
    ckpt_dir, res_dir = out / "checkpoints", out / "metrics"
    for d in (ckpt_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits = load_job_splits(job)
    model, dcfg = build_model(job["model"], pretrained=True, drop_path_rate=job.get("drop_path_rate"))
    size, mean, std = dcfg["img_size"], dcfg["mean"], dcfg["std"]
    train_df = splits[f"train_{job['variant']}"]
    bs = job["batch_size"]
    common = dict(num_workers=num_workers, pin_memory=device.type == "cuda",
                  persistent_workers=num_workers > 0)

    def ds(df, train):
        return MRIDataset(df, job["img_dir"], build_transforms(size, mean, std, train=train,
                                                               augment=job.get("augment", "base_paper")))

    if job.get("sampler"):  # every class is drawn equally often (with replacement); epoch length unchanged
        from torch.utils.data import WeightedRandomSampler
        counts = np.bincount(train_df["y"], minlength=NUM_CLASSES)
        weights = torch.as_tensor(1.0 / counts[train_df["y"].to_numpy()], dtype=torch.double)
        gen = torch.Generator().manual_seed(job.get("seed", SEED))
        train_dl = DataLoader(ds(train_df, True), batch_size=bs, drop_last=True, generator=gen,
                              sampler=WeightedRandomSampler(weights, len(train_df), replacement=True, generator=gen),
                              **common)
    else:
        train_dl = DataLoader(ds(train_df, True), batch_size=bs, shuffle=True, drop_last=True, **common)
    val_dl = DataLoader(ds(splits["val"], False), batch_size=bs * 2, **common)
    test_dl = DataLoader(ds(splits["test"], False), batch_size=bs * 2, num_workers=num_workers)

    print(f"\n=== {job['run_id']} | train {len(train_df)} | {count_params(model):.1f}M params | "
          f"input {size}px | device {device} ===", flush=True)
    w = None
    if job.get("class_weights"):
        w = class_weights_from_targets(train_df["y"].to_numpy(), NUM_CLASSES)
        print("class weights:", dict(zip(CLASSES, w.round(decimals=3).tolist())), flush=True)
    criterion = build_loss(job.get("loss", "ce"), class_weights=w, label_smoothing=job.get("label_smoothing", 0.0))
    t0 = time.time()
    extra = {}
    if job.get("smote"):
        # train set without augmentation, for feature extraction
        feat_dl = DataLoader(ds(train_df, False), batch_size=bs * 2, num_workers=num_workers)
        history, extra = smote_head(model, job, feat_dl, val_dl, device, ckpt_dir / f"{job['tag']}.pth")
    else:
        history = fit(model, train_dl, val_dl, device, ckpt_dir / f"{job['tag']}.pth", epochs=job["epochs"],
                      lr=job["lr"], weight_decay=job["weight_decay"], patience=job["patience"], criterion=criterion,
                      max_steps_per_epoch=2 if job["smoke"] else None, mix=job.get("mix", False),
                      mix_prob=job.get("mix_prob", 1.0), ema_decay=job.get("ema_decay"))
    train_minutes = (time.time() - t0) / 60

    y_true, probs = predict(model, test_dl, device, tta=job.get("tta", False))
    y_val, val_probs = predict(model, val_dl, device, tta=job.get("tta", False))
    m = compute_metrics(y_true, probs)
    pd.DataFrame(history).to_csv(res_dir / f"{job['tag']}_history.csv", index=False)
    save_json({"run_id": job["run_id"], "job": job, "train_images": len(train_df), **extra, "metrics": m,
               "history": history},
              res_dir / f"{job['tag']}_metrics.json")
    np.save(res_dir / f"{job['tag']}_test_probs.npy", probs)
    np.save(res_dir / f"{job['tag']}_test_labels.npy", y_true)
    np.save(res_dir / f"{job['tag']}_val_probs.npy", val_probs)
    np.save(res_dir / f"{job['tag']}_val_labels.npy", y_val)
    append_result(results_csv, {
        "run_id": job["run_id"], "task": job["task"], "model": job["model"], "preprocessing": job["pipeline"],
        "balancing": job["balancing"], "data_variant": job["variant"], "train_images": len(train_df),
        "epochs_run": len(history), "params_M": round(count_params(model), 1),
        "train_minutes": round(train_minutes, 1)}, m)
    print(f"=== done {job['run_id']}: test acc {m['accuracy']:.4f} | macro-F1 {m['f1_macro']:.4f} | "
          f"AUC {m['auc_macro_ovr']:.4f} | {train_minutes:.1f} min ===", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return m


def _features(model, loader, device):
    """Penultimate-layer CNN features (after global pooling) and labels for every image in `loader`."""
    import torch
    model.eval()
    feats, ys = [], []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in loader:
            f = model.forward_head(model.forward_features(x.to(device)), pre_logits=True)
            feats.append(f.float().cpu())
            ys.append(y)
    return torch.cat(feats).numpy(), torch.cat(ys).numpy()


def smote_head(model, job, feat_dl, val_dl, device, ckpt_path, epochs: int = 200, lr: float = 1e-3):
    """SMOTE on CNN features.

    1. Load the trained network `job["backbone_ckpt"]` (the base-paper model trained on the same data).
    2. Extract its features for the training images and oversample the minority classes with SMOTE
       (synthetic samples on the line between a sample and one of its 5 nearest same-class neighbours).
    3. Retrain only the final (linear) layer on the balanced features; keep the epoch with the best
       validation macro-F1. The convolutional layers are unchanged."""
    import torch
    import torch.nn as nn
    from imblearn.over_sampling import SMOTE
    from sklearn.metrics import f1_score
    from .config import SEED

    if job.get("backbone_ckpt") and Path(job["backbone_ckpt"]).exists():
        model.load_state_dict(torch.load(job["backbone_ckpt"], map_location="cpu"))
    elif not job["smoke"]:
        raise FileNotFoundError(f"backbone checkpoint not found: {job.get('backbone_ckpt')}")
    model.to(device)
    xtr, ytr = _features(model, feat_dl, device)
    xva, yva = _features(model, val_dl, device)
    before = np.bincount(ytr, minlength=4).tolist()
    k = max(1, min(5, int(np.bincount(ytr).min()) - 1))
    xs, ys = SMOTE(k_neighbors=k, random_state=SEED).fit_resample(xtr, ytr)
    after = np.bincount(ys, minlength=4).tolist()
    print(f"SMOTE: class counts {before} -> {after} ({len(ys) - len(ytr)} synthetic feature vectors)", flush=True)

    head = model.get_classifier()
    xs_t, ys_t = torch.tensor(xs, device=device), torch.tensor(ys, device=device)
    xva_t = torch.tensor(xva, device=device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    history, best = [], -1.0
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(ys_t), generator=gen).to(device)
        tot = 0.0
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = ce(head(xs_t[idx]), ys_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            tr_pred = head(xs_t).argmax(1).cpu().numpy()
            va_logits = head(xva_t)
            va_loss = ce(va_logits, torch.tensor(yva, device=device)).item()
            va_pred = va_logits.argmax(1).cpu().numpy()
        row = {"epoch": ep, "train_loss": tot / len(ys_t), "train_acc": float((tr_pred == ys).mean()),
               "train_f1": float(f1_score(ys, tr_pred, average="macro")), "val_loss": va_loss,
               "val_acc": float((va_pred == yva).mean()), "val_f1": float(f1_score(yva, va_pred, average="macro")),
               "lr": lr, "seconds": 0.0}
        history.append(row)
        if row["val_f1"] > best:
            best = row["val_f1"]
            torch.save(model.state_dict(), ckpt_path)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"final layer retrained on SMOTE features: best val macro-F1 {best:.4f}", flush=True)
    return history, {"smote_class_counts_before": before, "smote_class_counts_after": after}


def merge_results(sources: list[Path], dest: str | Path) -> pd.DataFrame:
    """Merge worker result files into the shared CSV (a re-run replaces the row with the same run_id)."""
    dest = Path(dest)
    frames = [pd.read_csv(dest)] if dest.exists() else []
    frames += [pd.read_csv(s) for s in sources if Path(s).exists()]
    df = pd.concat(frames, ignore_index=True).drop_duplicates("run_id", keep="last")
    df.to_csv(dest, index=False)
    return df


def _gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def run_jobs(jobs: list[dict], results_csv: str | Path, poll_seconds: int = 30) -> pd.DataFrame:
    """Run all jobs, in parallel over GPUs when there are 2+, and return the shared results table."""
    results_csv = Path(results_csv)
    n_gpu = _gpu_count()
    if n_gpu < 2 or len(jobs) < 2:
        print(f"running {len(jobs)} job(s) one after another ({'1 GPU' if n_gpu else 'CPU'})")
        for job in jobs:
            run_experiment(job, results_csv)
        return pd.read_csv(results_csv)

    n = min(n_gpu, len(jobs))
    log_dir = Path(jobs[0]["out_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs_file = log_dir / "jobs.json"
    jobs_file.write_text(json.dumps(jobs, indent=2))
    print(f"running {len(jobs)} jobs on {n} GPUs in parallel "
          f"({', '.join(str(len(jobs[i::n])) for i in range(n))} jobs per GPU); logs in {log_dir}")

    worker_csvs = [results_csv.with_name(f"{results_csv.stem}_worker{i}.csv") for i in range(n)]
    for w in worker_csvs:
        w.unlink(missing_ok=True)

    procs, logs, offsets = [], [], []
    for i in range(n):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "PYTHONPATH": str(ROOT), "TQDM_DISABLE": "1",
               "PYTHONUNBUFFERED": "1"}
        log = log_dir / f"worker{i}.log"
        fh = open(log, "w")
        procs.append(subprocess.Popen([sys.executable, "-m", "src.experiment", str(jobs_file), "--worker", str(i),
                                       "--n-workers", str(n), "--results-csv", str(worker_csvs[i])], cwd=ROOT, env=env, stdout=fh,
                                      stderr=subprocess.STDOUT))
        logs.append(log)
        offsets.append(0)

    def show_new_lines():
        for i, log in enumerate(logs):
            with open(log, errors="replace") as f:
                f.seek(offsets[i])
                text = f.read()
                offsets[i] = f.tell()
            for line in text.splitlines():
                if line.strip() and ("epoch" in line or "===" in line or "Error" in line or "early stopping" in line):
                    print(f"[GPU{i}] {line.strip()}", flush=True)

    while any(p.poll() is None for p in procs):
        time.sleep(poll_seconds)
        show_new_lines()
    show_new_lines()

    df = merge_results(worker_csvs, results_csv)
    failed = [i for i, p in enumerate(procs) if p.returncode != 0]
    if failed:
        for i in failed:
            print(f"\n----- worker {i} failed (exit {procs[i].returncode}); last lines of {logs[i]} -----")
            print("\n".join(logs[i].read_text(errors="replace").splitlines()[-40:]))
        raise RuntimeError(f"GPU worker(s) {failed} failed; finished runs are saved in {results_csv}")
    return df


def _worker_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--n-workers", type=int, required=True)
    ap.add_argument("--results-csv", required=True)  # per-worker file; the launcher merges them
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text())[args.worker::args.n_workers]
    cpu_share = max(2, (os.cpu_count() or 4) // args.n_workers)
    for job in jobs:
        run_experiment(job, args.results_csv, num_workers=cpu_share)


if __name__ == "__main__":
    _worker_main()
