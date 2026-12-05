"""
train.py
Training loop and loss functions.
Written by Zohaa (Person 1); extended by Moteba (Person 2).

One call to run_experiment(config) does a full run:
  set seed -> build data + model -> train for N epochs -> keep the epoch
  with the best validation macro-F1 -> save checkpoint, validation logits,
  config, learning curves, confusion matrix, reliability diagram -> add one
  row to results/results.csv.

Where things go for a run called e.g. "B0_seed0":
  checkpoints/B0_seed0.pt          model weights (kept out of git)
  configs/B0_seed0.json            every setting of the run
  results/B0_seed0/val_logits.npy  raw validation outputs (+ labels.npy)
  results/B0_seed0/history.csv     loss/accuracy/F1/learning rate per epoch
  results/B0_seed0/*.png           learning curves, confusion matrix, reliability

WHAT PERSON 2 CHANGED (everything is switched by new config keys whose
defaults reproduce Person 1's B0/B1 runs exactly):
  - optimizer "adamw" with two learning rates (lr_backbone / lr_head) and
    weight decay that skips biases and BatchNorm parameters
  - LR schedule: "cosine" (with warm-up) or "step"
  - early stopping on validation macro-F1 (patience)
  - a new loss "logit_adjusted" (Menon et al., 2021)
  - model.eval() is now called explicitly before every validation pass
  - the model's parameter counts (trainable and total) are saved
"""

import math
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
from models import build_model, count_parameters, verify_dropout_head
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


class LogitAdjustedLoss(nn.Module):
    """Logit-adjusted cross-entropy (Menon et al., 2021)  [Person 2].

    Training:  CE( logits + tau * log(prior) , target )
    Inference: use the plain logits, no adjustment.

    Why it is different from weighted CE: weighted CE multiplies the loss of
    rare images, which makes the model over-predict rare classes (we saw ~10
    "df" predictions for 1 true df). Logit adjustment instead shifts the
    scores by the class prior during training. The network has to produce
    large logits for a rare class to win *despite* the shift, so after
    training the plain logits are already balanced between classes. It is
    "Fisher-consistent" for balanced error, which weighted CE is not when
    the network can fit the training set.
    tau = 1 is the theoretical value; tau = 0 is plain cross-entropy.
    """

    def __init__(self, train_labels, tau=1.0, num_classes=7):
        super().__init__()
        counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
        prior = counts / counts.sum()
        self.register_buffer("adjust", torch.tensor(tau * np.log(prior), dtype=torch.float32))

    def forward(self, logits, targets):
        return F.cross_entropy(logits + self.adjust, targets)


def make_loss(name, train_labels=None, focal_gamma=2.0, la_tau=1.0):
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=inverse_frequency_weights(train_labels))
    if name == "focal":
        return FocalLoss(gamma=focal_gamma)
    if name == "logit_adjusted":
        return LogitAdjustedLoss(train_labels, tau=la_tau)
    raise ValueError(f"unknown loss: {name}")


# ------------------------------------------------- optimizer and schedule

def make_optimizer(model, cfg):
    """Build the optimizer from the config.  [Person 2]

    Legacy path (B0/B1): plain Adam, one learning rate, no weight decay. This
    is exactly what Person 1's version did, so those runs still reproduce.

    Otherwise: parameters are split into a backbone group (lr_backbone) and
    a head group (lr_head). Weight decay is applied to weight matrices and
    conv kernels only, not to biases or BatchNorm scales, which is the usual
    recipe because decaying them only hurts. Frozen parameters are skipped.
    """
    lr, wd = cfg["lr"], cfg["weight_decay"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    if cfg["optimizer"] == "adam" and cfg["lr_backbone"] is None \
            and cfg["lr_head"] is None and wd == 0:
        return torch.optim.Adam(trainable, lr=lr)

    lr_bb = cfg["lr_backbone"] if cfg["lr_backbone"] is not None else lr
    lr_hd = cfg["lr_head"] if cfg["lr_head"] is not None else lr
    buckets = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "backbone" if n.startswith("backbone.") else "head"
        decay = wd > 0 and p.ndim > 1
        buckets.setdefault((part, decay), []).append(p)
    groups = [{"params": ps, "name": part + ("" if decay else "_nodecay"),
               "lr": lr_bb if part == "backbone" else lr_hd,
               "weight_decay": wd if decay else 0.0}
              for (part, decay), ps in buckets.items()]
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(groups)
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(groups)
    raise ValueError(f"unknown optimizer: {cfg['optimizer']}")


def make_scheduler(optimizer, cfg):
    """Learning-rate schedule, stepped once per epoch.  [Person 2]

    "none":   constant learning rate (B0/B1)
    "cosine": linear warm-up for `warmup_epochs`, then cosine decay down to
              min_lr_ratio * base lr. Warm-up protects the pretrained
              weights from a big first update by the freshly initialised head.
    "step":   multiply the lr by step_gamma every step_size epochs
    """
    kind, E, w = cfg["scheduler"], cfg["epochs"], cfg["warmup_epochs"]
    if kind == "none":
        return None
    if kind == "cosine":
        floor = cfg["min_lr_ratio"]

        def factor(e):                       # e = 0-based epoch number
            if w > 0 and e < w:
                return (e + 1) / (w + 1)
            progress = (e - w) / max(1, E - w)
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, cfg["step_size"], cfg["step_gamma"])
    raise ValueError(f"unknown scheduler: {kind}")


def current_lrs(optimizer):
    """Learning rate of the backbone group and of the head group (for history.csv)."""
    out = {"lr_backbone": None, "lr_head": None}
    for g in optimizer.param_groups:
        key = "lr_backbone" if g.get("name", "").startswith("backbone") else "lr_head"
        out[key] = g["lr"]
    if out["lr_backbone"] is None:            # single-group (legacy) optimizer
        out["lr_backbone"] = out["lr_head"]
    return out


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
    B1 are on the same scale and can be compared.

    [Person 2] model.eval() is called here explicitly. The pretrained models
    have Dropout and BatchNorm, which behave differently in train mode, so
    we must not rely on ev.predict() to switch them off.
    """
    model.eval()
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
    "loss": "ce",              # "ce", "weighted_ce", "focal" or "logit_adjusted"
    "focal_gamma": 2.0,
    "la_tau": 1.0,             # strength of logit adjustment (Person 2)
    "augment": False,
    "weighted_sampler": False,
    "norm": "dataset",         # "dataset" (baseline) or "imagenet" (pretrained models)
    "num_workers": 4,
    "amp": True,
    "data_root": data.DERM_PATH,
    "notes": "",
    # ---- added by Person 2. These defaults reproduce Person 1's runs. ----
    "pretrained": True,        # False only for unit tests (no ImageNet download)
    "optimizer": "adam",       # "adam" or "adamw"
    "lr_backbone": None,       # None -> use `lr`
    "lr_head": None,           # None -> use `lr`
    "weight_decay": 0.0,
    "scheduler": "none",       # "none", "cosine" or "step"
    "warmup_epochs": 0,
    "min_lr_ratio": 0.01,      # cosine floor, as a fraction of the base lr
    "step_size": 5,
    "step_gamma": 0.1,
    "patience": None,          # stop if val macro-F1 has not improved for this many epochs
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

    model = build_model(cfg["model_name"], pretrained=cfg["pretrained"]).to(device)
    if hasattr(model, "head"):                      # every pretrained model (Person 3 needs this)
        cfg["dropout_p"] = verify_dropout_head(model)
    criterion = make_loss(cfg["loss"], train_labels, cfg["focal_gamma"],
                          cfg["la_tau"]).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda") if (cfg["amp"] and device.type == "cuda") else None

    cfg["n_parameters"] = count_parameters(model)                      # trainable
    cfg["n_parameters_total"] = count_parameters(model, trainable_only=False)
    cfg["device"] = str(device)
    print(f"[{run}] {cfg['description']} | {cfg['n_parameters']:,} trainable of "
          f"{cfg['n_parameters_total']:,} parameters | {device}")

    rows, best_f1, best_epoch = [], -1.0, -1
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        lrs = current_lrs(optimizer)
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion,
                                          optimizer, device, scaler)
        va_loss, va_acc, va_f1, _, _ = validate(model, loaders["val"], device)
        if scheduler is not None:
            scheduler.step()
        rows.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                     "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1,
                     **lrs})
        marker = ""
        # keep the best epoch by validation macro-F1 (our plan's rule), not the last one
        if va_f1 > best_f1:
            best_f1, best_epoch = va_f1, epoch
            torch.save(model.state_dict(), ckpt_path)
            marker = "  <- best so far, saved"
        print(f"  epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} macroF1 {va_f1:.3f} | "
              f"{time.time() - t0:.0f}s{marker}")
        # early stopping on validation macro-F1 (Person 2)
        if cfg["patience"] is not None and epoch - best_epoch >= cfg["patience"]:
            print(f"  early stop: no val macro-F1 improvement for {cfg['patience']} epochs")
            break

    history = pd.DataFrame(rows)
    history.to_csv(os.path.join(run_dir, "history.csv"), index=False)
    plot_history(history, f"{run}: {cfg['description']}",
                 os.path.join(run_dir, "learning_curves.png"))

    # reload the best epoch and evaluate it properly, saving its logits
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    logits, labels = ev.predict(model, loaders["val"], device,
                                save_path=os.path.join(run_dir, "val_logits.npy"))
    metrics = ev.compute_metrics(logits, labels)
    ev.plot_confusion_matrix(logits, labels, f"{run} val",
                             os.path.join(run_dir, "confusion_matrix.png"))
    ev.plot_reliability_diagram(logits, labels, title=f"{run} val",
                                out_path=os.path.join(run_dir, "reliability.png"))

    cfg["best_epoch"] = best_epoch
    cfg["epochs_run"] = len(rows)
    cfg["train_minutes"] = round((time.time() - start) / 60, 1)
    save_config(cfg, os.path.join("configs", f"{run}.json"))
    ev.log_result(cfg["model_id"], cfg["description"], cfg["seed"], metrics,
                  notes=f"best epoch {best_epoch}/{cfg['epochs']} (ran {len(rows)}). "
                        f"{cfg['notes']}".strip())
    print(f"[{run}] done in {cfg['train_minutes']} min, best epoch {best_epoch}")
    ev.print_metrics(metrics)
    return metrics
