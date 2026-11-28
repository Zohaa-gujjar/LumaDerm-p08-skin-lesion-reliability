"""
evaluate.py
The measuring tools for the whole project. Written by Zohaa (Person 1).

Main idea: every function here works on SAVED LOGITS + LABELS, not on a
model. Logits are the raw scores the network outputs before softmax. Once a
model's validation logits are saved, anyone in the group can compute any
metric or plot for it later without loading or retraining the model.

Contents
  predict ..................... run a model once, save its logits
  softmax ..................... logits -> probabilities
  compute_metrics ............. accuracy, balanced acc, macro-F1, per-class
                                numbers, AUROC, safety + calibration metrics
  expected_calibration_error .. ECE with 15 bins
  nll, brier_score ............ the other two calibration metrics
  max_softmax, entropy ........ uncertainty scores for each image
  risk_coverage ............... risk-coverage curve and AURC
  metrics_at_coverage ......... accuracy / malignant recall when only the
                                most confident X% of images are kept
  plot_confusion_matrix, plot_reliability_diagram, plot_risk_coverage
  log_result .................. append one row to results/results.csv
  self_test ................... runs everything on random logits
"""

import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support, roc_auc_score,
                             confusion_matrix)

from utils import RESULTS_COLUMNS, init_results_csv

SHORT_NAMES = ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]
MALIGNANT = [0, 2, 3]   # mel, bcc, akiec (same as data.py / classes.json)
NUM_CLASSES = 7


# ------------------------------------------------------------- predictions

@torch.no_grad()
def predict(model, loader, device, save_path=None):
    """Run the model over a loader once and return (logits, labels) as numpy.

    model.eval() switches off dropout and makes batch-norm use its stored
    statistics, so predictions don't change from run to run.
    If save_path is given (e.g. 'results/B0_seed0/val_logits.npy') the
    logits are saved there and the labels next to them as labels.npy.
    The loader must NOT shuffle, otherwise logits and labels won't line up.
    """
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        out = model(x.to(device, non_blocking=True))
        all_logits.append(out.float().cpu())
        all_labels.append(y)
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        np.save(save_path, logits)
        np.save(os.path.join(os.path.dirname(save_path), "labels.npy"), labels)
    return logits, labels


def softmax(logits):
    """Numerically safe softmax: subtract the row max before exp so that big
    logits don't overflow. This doesn't change the result mathematically."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------ calibration metrics

def expected_calibration_error(probs, labels, n_bins=15):
    """ECE: how far confidence is from actual accuracy, on average.

    Each image's confidence is its highest probability. Images are put into
    15 equal-width bins by confidence (0-1/15, 1/15-2/15, ...). In each bin I
    compare the average confidence with the fraction actually correct, and
    take a weighted average of those gaps (weight = share of images in bin).
    0 = perfectly calibrated.
    """
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(conf[in_bin].mean() - correct[in_bin].mean())
    return float(ece)


def nll(probs, labels, eps=1e-12):
    """Negative log-likelihood: average of -log(probability of the true class).

    Punishes confident wrong answers very hard (log of a tiny number).
    eps stops log(0) from becoming infinity.
    """
    return float(-np.mean(np.log(probs[np.arange(len(labels)), labels] + eps)))


def brier_score(probs, labels):
    """Multi-class Brier score: squared distance between the probability
    vector and the one-hot true label, summed over classes, averaged over
    images. 0 is perfect, 2 is the worst possible."""
    onehot = np.eye(probs.shape[1])[labels]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


# ----------------------------------------------------------- main metrics

def compute_metrics(logits, labels, n_bins=15):
    """All the numbers we report for one model on one split.

    Returns a dict. Per-class lists follow the class order in classes.json.
    """
    probs = softmax(logits)
    preds = probs.argmax(axis=1)
    m = {}

    # overall
    m["acc"] = float(accuracy_score(labels, preds))
    # balanced accuracy = average of per-class recalls, so every class counts equally
    m["bal_acc"] = float(balanced_accuracy_score(labels, preds))
    m["macro_f1"] = float(f1_score(labels, preds, average="macro",
                                   labels=list(range(NUM_CLASSES)), zero_division=0))

    # per class
    p, r, f, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(NUM_CLASSES)), zero_division=0)
    m["precision"] = p.tolist()
    m["recall"] = r.tolist()
    m["f1"] = f.tolist()
    m["support"] = support.tolist()

    # one-vs-rest AUROC: "how well does P(class c) rank class-c images above
    # all others". Needs at least one positive and one negative, else NaN.
    aucs = []
    for c in range(NUM_CLASSES):
        y_c = (labels == c).astype(int)
        if 0 < y_c.sum() < len(y_c):
            aucs.append(float(roc_auc_score(y_c, probs[:, c])))
        else:
            aucs.append(float("nan"))
    m["auroc"] = aucs
    m["macro_auroc"] = float(np.nanmean(aucs))

    # safety: recall of the three dangerous classes
    m["recall_mel"] = float(r[0])
    m["recall_bcc"] = float(r[2])
    m["recall_akiec"] = float(r[3])
    # of all truly malignant images, what fraction did we call one of the
    # BENIGN classes? (calling melanoma "bcc" is a mistake but still gets
    # flagged as cancer, so it isn't counted here)
    is_mal = np.isin(labels, MALIGNANT)
    pred_benign = ~np.isin(preds, MALIGNANT)
    m["mal_as_benign"] = float((is_mal & pred_benign).sum() / max(is_mal.sum(), 1))

    # calibration
    m["ece"] = expected_calibration_error(probs, labels, n_bins)
    m["nll"] = nll(probs, labels)
    m["brier"] = brier_score(probs, labels)
    return m


def print_metrics(m):
    """Short readable summary in the notebook."""
    print(f"acc {m['acc']:.3f} | bal_acc {m['bal_acc']:.3f} | macro_f1 {m['macro_f1']:.3f} "
          f"| macro_auroc {m['macro_auroc']:.3f}")
    print(f"recall mel {m['recall_mel']:.3f}, bcc {m['recall_bcc']:.3f}, "
          f"akiec {m['recall_akiec']:.3f} | malignant->benign {m['mal_as_benign']:.3f}")
    print(f"ECE {m['ece']:.3f} | NLL {m['nll']:.3f} | Brier {m['brier']:.3f}")
    table = pd.DataFrame({"n": m["support"], "precision": m["precision"],
                          "recall": m["recall"], "f1": m["f1"], "auroc": m["auroc"]},
                         index=SHORT_NAMES).round(3)
    print(table)


# ------------------------------------------------------- uncertainty scores

def max_softmax(probs):
    """Confidence = the highest class probability. High = sure."""
    return probs.max(axis=1)


def entropy(probs, eps=1e-12):
    """Predictive entropy: -sum p log p. 0 when all probability is on one
    class, log(7) = 1.95 when spread evenly. High = unsure."""
    return -np.sum(probs * np.log(probs + eps), axis=1)


# ------------------------------------------------------- risk vs coverage

def risk_coverage(confidence, correct):
    """Risk-coverage curve and AURC.

    Imagine the model is only allowed to answer for its most confident
    images. Sort images from most to least confident; keeping the top k
    means coverage = k/n, and risk = error rate among those k.
    A good uncertainty score puts the mistakes at the end, so risk stays low
    until coverage is high.

    AURC = average risk over all coverage levels (area under the curve).
    Lower is better.
    Returns (coverage array, risk array, aurc).
    """
    order = np.argsort(-confidence, kind="stable")
    errors = 1.0 - np.asarray(correct, dtype=float)[order]
    k = np.arange(1, len(errors) + 1)
    risk = np.cumsum(errors) / k
    coverage = k / len(errors)
    return coverage, risk, float(risk.mean())


def metrics_at_coverage(probs, labels, coverage, confidence=None):
    """Keep only the most confident `coverage` fraction (e.g. 0.9) of images
    and report accuracy and malignant recall on what's kept.

    Malignant recall here counts a deferred malignant image as NOT caught by
    the model, so it is "malignant images the model kept AND called malignant,
    divided by all malignant images". The deferred ones go to a doctor.
    """
    if confidence is None:
        confidence = max_softmax(probs)
    n_keep = int(round(coverage * len(labels)))
    keep = np.argsort(-confidence, kind="stable")[:n_keep]
    preds = probs.argmax(axis=1)
    kept_acc = float((preds[keep] == labels[keep]).mean()) if n_keep else float("nan")
    is_mal = np.isin(labels, MALIGNANT)
    caught = np.zeros(len(labels), bool)
    caught[keep] = np.isin(preds[keep], MALIGNANT)
    mal_recall = float((caught & is_mal).sum() / max(is_mal.sum(), 1))
    return {"coverage": coverage, "acc": kept_acc, "malignant_recall": mal_recall,
            "n_deferred": int(len(labels) - n_keep)}


# ------------------------------------------------------------------ plots

def plot_confusion_matrix(logits, labels, title="", out_path=None):
    """Two panels: raw counts, and rows normalised (each row = true class,
    so the diagonal of the right panel is the recall of that class)."""
    import matplotlib.pyplot as plt

    preds = logits.argmax(axis=1)
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mat, fmt, name in [(axes[0], cm, "d", "counts"),
                               (axes[1], cm_norm, ".2f", "normalised by true class")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(SHORT_NAMES)
        ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(SHORT_NAMES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{title} ({name})", fontsize=10)
        thresh = mat.max() / 2
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return cm


def plot_reliability_diagram(logits, labels, n_bins=15, title="", out_path=None):
    """Bars = actual accuracy in each confidence bin. The diagonal is perfect
    calibration. Bars below the diagonal = overconfident. The small panel
    underneath shows how many images fall in each bin."""
    import matplotlib.pyplot as plt

    probs = softmax(logits)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    accs, counts = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        counts.append(int(in_bin.sum()))
        accs.append(correct[in_bin].mean() if in_bin.any() else 0.0)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(4.8, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.bar(centers, accs, width=1 / n_bins, edgecolor="black", alpha=0.8, label="accuracy")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    ece = expected_calibration_error(probs, labels, n_bins)
    ax.set_ylabel("accuracy in bin")
    ax.set_title(f"{title}  ECE = {ece:.3f}", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax2.bar(centers, counts, width=1 / n_bins, edgecolor="black", color="gray")
    ax2.set_xlabel("confidence (max softmax)")
    ax2.set_ylabel("images")
    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_risk_coverage(curves, out_path=None, title="Risk-coverage"):
    """curves: dict like {"B0": (logits, labels), "B3": (logits, labels)}.
    Uses max-softmax as the confidence. Person 3 can pass other models later."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    for name, (lg, lb) in curves.items():
        pr = softmax(lg)
        cov, risk, aurc = risk_coverage(max_softmax(pr), pr.argmax(1) == lb)
        ax.plot(cov, risk, label=f"{name} (AURC {aurc:.3f})")
    ax.set_xlabel("coverage (fraction of images the model answers)")
    ax.set_ylabel("risk (error rate on answered images)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- logging

def log_result(model_id, description, seed, metrics, notes="",
               path="results/results.csv"):
    """Append one row to results.csv using the agreed column order.
    Always validation numbers (the 'val_' columns)."""
    init_results_csv(path)
    row = {
        "model_id": model_id, "description": description, "seed": seed,
        "val_acc": metrics["acc"], "val_bal_acc": metrics["bal_acc"],
        "val_macro_f1": metrics["macro_f1"], "val_ece": metrics["ece"],
        "val_nll": metrics["nll"], "val_brier": metrics["brier"],
        "recall_mel": metrics["recall_mel"], "recall_bcc": metrics["recall_bcc"],
        "recall_akiec": metrics["recall_akiec"], "notes": notes,
    }
    pd.DataFrame([row], columns=RESULTS_COLUMNS).round(4).to_csv(
        path, mode="a", header=False, index=False)


def summarise_results(path="results/results.csv", model_ids=None):
    """Mean and std over seeds for each model, for the report table."""
    df = pd.read_csv(path)
    if model_ids:
        df = df[df["model_id"].isin(model_ids)]
    num = [c for c in RESULTS_COLUMNS if c.startswith(("val_", "recall_"))]
    return df.groupby("model_id")[num].agg(["mean", "std"]).round(3)


# --------------------------------------------------------------- self test

def self_test(out_dir="results/_selftest"):
    """Run every function on fake logits to make sure nothing crashes, plus
    a few checks where I know what the answer must be."""
    rng = np.random.default_rng(0)
    n = 500
    labels = rng.integers(0, NUM_CLASSES, n)

    # 1) random logits: accuracy should be near chance (1/7 = 0.14)
    logits = rng.normal(size=(n, NUM_CLASSES))
    m = compute_metrics(logits, labels)
    assert 0.05 < m["acc"] < 0.25, m["acc"]

    # 2) perfect, very confident model: everything should be ideal
    perfect = np.eye(NUM_CLASSES)[labels] * 20
    mp = compute_metrics(perfect, labels)
    assert mp["acc"] == 1 and mp["macro_f1"] == 1 and mp["ece"] < 1e-3
    assert mp["nll"] < 1e-3 and mp["mal_as_benign"] == 0

    # 3) risk-coverage: if the confident images are exactly the correct ones,
    #    risk must be 0 until coverage reaches the accuracy
    correct = rng.random(n) < 0.7
    conf = correct + rng.random(n) * 0.1
    cov, risk, aurc = risk_coverage(conf, correct)
    assert risk[correct.sum() - 1] == 0

    # 4) softmax rows sum to 1 even for huge logits
    assert np.allclose(softmax(np.array([[1000.0, 0, -1000]])).sum(), 1)

    # 5) plots and logging run
    plot_confusion_matrix(logits, labels, "self test", f"{out_dir}/cm.png")
    plot_reliability_diagram(logits, labels, title="self test", out_path=f"{out_dir}/rel.png")
    plot_risk_coverage({"random": (logits, labels), "perfect": (perfect, labels)},
                       f"{out_dir}/rc.png")
    log_result("SELFTEST", "random logits", 0, m, "delete me", f"{out_dir}/results.csv")
    print(metrics_at_coverage(softmax(logits), labels, 0.8))
    print("self test passed")
    return m
