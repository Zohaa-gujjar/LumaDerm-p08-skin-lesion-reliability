"""
train.py
Training loop and loss functions. Written by Zohaa (Person 1).

One call to run_experiment(config) does a full run:
  set seed -> build data + model -> train for N epochs -> keep the epoch
  with the best validation macro-F1 -> save checkpoint, validation logits,
  config, learning curves, confusion matrix, reliability diagram -> add one
  row to results/results.csv.

Where things go for a run called e.g. "B0_seed0":
  checkpoints/B0_seed0.pt          model weights (kept out of git)
  configs/B0_seed0.json            every setting of the run
  results/B0_seed0/val_logits.npy  raw validation outputs (+ labels.npy)
  results/B0_seed0/history.csv     loss/accuracy/F1 per epoch
  results/B0_seed0/*.png           learning curves, confusion matrix, reliability
"""

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

import data
import evaluate as ev
from models import build_model, count_parameters
from utils import set_seed, get_device, save_config


# ------------------------------------------------------------------ losses

def inverse_frequency_weights(train_labels, num_classes=7):
    """Class weights = 1 / class frequency, scaled so the average weight is 1.

    weight_c = N / (K * n_c). Nevus (6705 images) gets about 0.21, and
    dermatofibroma (115 images) about 12.4. So one mistake on a
    dermatofibroma costs as much as ~58 mistakes on a nevus.
    """
    counts = np.bincount(train_labels, minlength=num_classes).astype(float)
    w = len(train_labels) / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017): FL = -(1 - p_t)^gamma * log(p_t)

    p_t is the probability given to the true class. For an easy image
    (p_t = 0.95) the factor (1 - p_t)^2 = 0.0025, so it barely counts. For a
    hard image (p_t = 0.2) the factor is 0.64. Training then focuses on the
    hard images, which in our data are mostly the rare classes, without
    hand-picked class weights. gamma = 0 gives back plain cross-entropy.
    """

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        log_p = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1 - pt) ** self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[targets]
        return loss.mean()


def make_loss(name, train_labels=None, focal_gamma=2.0):
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=inverse_frequency_weights(train_labels))
    if name == "focal":
        return FocalLoss(gamma=focal_gamma)
    raise ValueError(f"unknown loss: {name}")


# ------------------------------------------------------------- one epoch

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """One pass over the training data. Returns (mean loss, accuracy)."""
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # mixed precision (float16) on the GPU: same maths, about 2x faster on a T4
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=scaler is not None):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()     # scaling stops tiny float16 gradients becoming 0
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def validate(model, loader, device):
    """Validation pass. Loss here is always PLAIN cross-entropy, even when
    training uses weighted CE or focal loss, so the val-loss curves of B0 and
    B1 are on the same scale and can be compared."""
    logits, labels = ev.predict(model, loader, device)
    lg, lb = torch.from_numpy(logits), torch.from_numpy(labels)
    val_loss = F.cross_entropy(lg, lb).item()
    preds = logits.argmax(1)
    acc = float((preds == labels).mean())
    macro_f1 = float(f1_score(labels, preds, average="macro",
                              labels=list(range(7)), zero_division=0))
    return val_loss, acc, macro_f1, logits, labels


# ---------------------------------------------------------- learning curves

def plot_history(history, title, out_path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    e = history["epoch"]
    axes[0].plot(e, history["train_loss"], label="train (training loss)")
    axes[0].plot(e, history["val_loss"], label="val (plain CE)")
    axes[0].set_title("loss"); axes[0].legend(fontsize=8)
    axes[1].plot(e, history["train_acc"], label="train")
    axes[1].plot(e, history["val_acc"], label="val")
    axes[1].set_title("accuracy"); axes[1].legend(fontsize=8)
    axes[2].plot(e, history["val_macro_f1"], color="tab:green")
    best = history["val_macro_f1"].idxmax()
    axes[2].scatter([e[best]], [history["val_macro_f1"][best]], color="red",
                    zorder=3, label=f"best epoch {e[best]}")
    axes[2].set_title("val macro-F1"); axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("epoch")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------ full run

DEFAULT_CONFIG = {
    "model_id": "B0",
    "description": "baseline CNN, plain CE, no augmentation",
    "model_name": "baseline_cnn",
    "seed": 0,
    "epochs": 20,
    "lr": 1e-3,
    "batch_size": 64,
    "loss": "ce",              # "ce", "weighted_ce" or "focal"
    "focal_gamma": 2.0,
    "augment": False,
    "weighted_sampler": False,
    "norm": "dataset",
    "num_workers": 4,
    "amp": True,
    "data_root": data.DERM_PATH,
    "notes": "",
}


def run_experiment(overrides):
    """Train one model with DEFAULT_CONFIG updated by `overrides`.
    Returns the validation metrics dict of the best epoch."""
    cfg = {**DEFAULT_CONFIG, **overrides}
    run = f"{cfg['model_id']}_seed{cfg['seed']}"
    run_dir = os.path.join("results", run)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = os.path.join("checkpoints", f"{run}.pt")

    set_seed(cfg["seed"])
    device = get_device()
    loaders = data.get_loaders(cfg["data_root"], batch_size=cfg["batch_size"],
                               seed=cfg["seed"], augment=cfg["augment"],
                               weighted_sampler=cfg["weighted_sampler"],
                               norm=cfg["norm"], num_workers=cfg["num_workers"])
    train_labels = loaders["train"].dataset.labels

    model = build_model(cfg["model_name"]).to(device)
    criterion = make_loss(cfg["loss"], train_labels, cfg["focal_gamma"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda") if (cfg["amp"] and device.type == "cuda") else None

    cfg["n_parameters"] = count_parameters(model)
    cfg["device"] = str(device)
    print(f"[{run}] {cfg['description']} | {cfg['n_parameters']:,} parameters | {device}")

    rows, best_f1, best_epoch = [], -1.0, -1
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion,
                                          optimizer, device, scaler)
        va_loss, va_acc, va_f1, _, _ = validate(model, loaders["val"], device)
        rows.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                     "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1})
        marker = ""
        # keep the best epoch by validation macro-F1 (our plan's rule), not the last one
        if va_f1 > best_f1:
            best_f1, best_epoch = va_f1, epoch
            torch.save(model.state_dict(), ckpt_path)
            marker = "  <- best so far, saved"
        print(f"  epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} macroF1 {va_f1:.3f} | "
              f"{time.time() - t0:.0f}s{marker}")

    history = pd.DataFrame(rows)
    history.to_csv(os.path.join(run_dir, "history.csv"), index=False)
    plot_history(history, f"{run}: {cfg['description']}",
                 os.path.join(run_dir, "learning_curves.png"))

    # reload the best epoch and evaluate it properly, saving its logits
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    logits, labels = ev.predict(model, loaders["val"], device,
                                save_path=os.path.join(run_dir, "val_logits.npy"))
    metrics = ev.compute_metrics(logits, labels)
    ev.plot_confusion_matrix(logits, labels, f"{run} val",
                             os.path.join(run_dir, "confusion_matrix.png"))
    ev.plot_reliability_diagram(logits, labels, title=f"{run} val",
                                out_path=os.path.join(run_dir, "reliability.png"))

    cfg["best_epoch"] = best_epoch
    cfg["train_minutes"] = round((time.time() - start) / 60, 1)
    save_config(cfg, os.path.join("configs", f"{run}.json"))
    ev.log_result(cfg["model_id"], cfg["description"], cfg["seed"], metrics,
                  notes=f"best epoch {best_epoch}/{cfg['epochs']}. {cfg['notes']}".strip())
    print(f"[{run}] done in {cfg['train_minutes']} min, best epoch {best_epoch}")
    ev.print_metrics(metrics)
    return metrics
