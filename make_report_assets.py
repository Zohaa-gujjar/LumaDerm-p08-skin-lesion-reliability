"""
make_report_assets.py
Builds the tables and figures for report sections 1-3 straight from our
saved results, so no number in the report is typed by hand.
Written by Zohaa.

The report itself lives on Overleaf, not in git. This script only makes the
generated files and zips them for upload. Run it from the repo folder AFTER
the B0/B1 runs exist:
    python make_report_assets.py
It writes (folder ignored by git):
    overleaf_assets/tables/baseline_classcounts.tex   images per class per split
    overleaf_assets/tables/baseline_ladder.tex        B0 / B1 summary (mean ± std over seeds)
    overleaf_assets/tables/baseline_perclass.tex      per-class recall of B0 / B1
    overleaf_assets/tables/baseline_predcounts.tex    how often each model predicts each class
    overleaf_assets/figures/*.png                  the figures sections 2-3 use
    overleaf_report_assets.zip                      both folders, ready to add to Overleaf
make_ladder_table() also works with any other model ids.
"""

import os
import shutil

import numpy as np
import pandas as pd

import evaluate as ev

SHORT = ev.SHORT_NAMES
NICE = {"B0": "B0 baseline (CE)", "B1_focal": "B1 focal loss",
        "B1_wce": "B1 weighted CE"}
SEEDS = [0, 1, 2]
OUT_DIR = "overleaf_assets"
TAB_DIR = f"{OUT_DIR}/tables"
FIG_DIR = f"{OUT_DIR}/figures"


def load_run(model_id, seed):
    d = os.path.join("results", f"{model_id}_seed{seed}")
    return np.load(os.path.join(d, "val_logits.npy")), np.load(os.path.join(d, "labels.npy"))


def seed_metrics(model_id, seeds=SEEDS):
    """compute_metrics for every seed of one model, recomputed from the logits."""
    out = []
    for s in seeds:
        lg, lb = load_run(model_id, s)
        out.append(ev.compute_metrics(lg, lb))
    return out


def fmt(values, digits=3):
    """'mean ± std' written compactly as $.810_{\\pm .022}$"""
    v = np.array(values, dtype=float)
    m, s = np.nanmean(v), np.nanstd(v, ddof=1) if len(v) > 1 else 0.0
    m_txt = f"{m:.{digits}f}".replace("0.", ".", 1) if m < 1 else f"{m:.{digits}f}"
    s_txt = f"{s:.{digits}f}".replace("0.", ".", 1)
    return f"${m_txt}_{{\\pm {s_txt}}}$"


def make_ladder_table(model_ids, path, caption, label, seeds=SEEDS):
    cols = [("acc", "Acc."), ("bal_acc", "Bal.\\ acc."), ("macro_f1", "Macro-F1"),
            ("macro_auroc", "AUROC"), ("recall_mel", "Rec.\\ mel"),
            ("recall_bcc", "Rec.\\ bcc"), ("recall_akiec", "Rec.\\ akiec"),
            ("mal_as_benign", "Mal.$\\to$ben.\\,$\\downarrow$"),
            ("ece", "ECE\\,$\\downarrow$"), ("nll", "NLL\\,$\\downarrow$"),
            ("brier", "Brier\\,$\\downarrow$")]
    lines = [
        "\\begin{table}[htbp]", "\\centering",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
        "Model & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule",
    ]
    for mid in model_ids:
        ms = seed_metrics(mid, seeds)
        cells = [fmt([m[k] for m in ms]) for k, _ in cols]
        lines.append(f"{NICE.get(mid, mid)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    _write(path, lines)


def make_perclass_table(model_ids, path, seeds=SEEDS):
    lg, lb = load_run(model_ids[0], seeds[0])
    n_val = np.bincount(lb, minlength=7)
    per_model = {mid: np.array([m["recall"] for m in seed_metrics(mid, seeds)])
                 for mid in model_ids}
    lines = [
        "\\begin{table}[htbp]", "\\centering",
        "\\caption{Per-class validation recall (mean $\\pm$ std over seeds 0--2). "
        "$n$ is the number of validation images; with $n=1$ (df) a recall can only be 0 or 1. "
        "Malignant classes are marked with $\\dagger$.}",
        "\\label{tab:perclass}", "\\small",
        "\\begin{tabular}{lc" + "c" * len(model_ids) + "}", "\\toprule",
        "Class & $n$ & " + " & ".join(NICE.get(m, m) for m in model_ids) + " \\\\",
        "\\midrule",
    ]
    for c, name in enumerate(SHORT):
        mark = "$^\\dagger$" if c in ev.MALIGNANT else ""
        cells = [fmt(per_model[m][:, c]) for m in model_ids]
        lines.append(f"{name}{mark} & {n_val[c]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    _write(path, lines)


def make_predcount_table(model_ids, path, seeds=SEEDS):
    lines = [
        "\\begin{table}[htbp]", "\\centering",
        "\\caption{How many validation images each model assigns to each class "
        "(mean over seeds 0--2, rounded) compared with the true counts.}",
        "\\label{tab:predcounts}", "\\small",
        "\\begin{tabular}{l" + "c" * 7 + "}", "\\toprule",
        "& " + " & ".join(SHORT) + " \\\\", "\\midrule",
    ]
    _, lb = load_run(model_ids[0], seeds[0])
    lines.append("True count & " + " & ".join(str(v) for v in np.bincount(lb, minlength=7)) + " \\\\")
    lines.append("\\midrule")
    for mid in model_ids:
        counts = np.mean([np.bincount(load_run(mid, s)[0].argmax(1), minlength=7)
                          for s in seeds], axis=0)
        lines.append(f"{NICE.get(mid, mid)} & " + " & ".join(f"{v:.0f}" for v in counts) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    _write(path, lines)


def make_classcount_table(path, csv_path="results/class_counts.csv"):
    df = pd.read_csv(csv_path, index_col=0)
    names = {"mel": "Melanoma", "nv": "Melanocytic nevus", "bcc": "Basal cell carcinoma",
             "akiec": "Actinic keratosis / Bowen's disease", "bkl": "Benign keratosis-like",
             "df": "Dermatofibroma", "vasc": "Vascular lesion"}
    lines = [
        "\\begin{table}[htbp]", "\\centering",
        "\\caption{Images per class in the official MedIMeta \\texttt{derm} splits. "
        "Malignant or pre-malignant classes are marked with $\\dagger$.}",
        "\\label{tab:classes}", "\\small",
        "\\begin{tabular}{rllrrrr}", "\\toprule",
        "Idx & Code & Class & Train & Val & Test & Train \\% \\\\", "\\midrule",
    ]
    for i, code in enumerate(df.index):
        mark = "$^\\dagger$" if i in ev.MALIGNANT else ""
        r = df.loc[code]
        lines.append(f"{i} & {code}{mark} & {names[code]} & {int(r['train'])} & "
                     f"{int(r['val'])} & {int(r['test'])} & {r['train_%']:.1f} \\\\")
    lines.append("\\midrule")
    lines.append(f"& & Total & {int(df['train'].sum())} & {int(df['val'].sum())} & "
                 f"{int(df['test'].sum())} & 100 \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    _write(path, lines)


def copy_figures():
    """Copy the figures the report uses into overleaf_assets/figures with fixed names."""
    os.makedirs(FIG_DIR, exist_ok=True)
    pairs = {
        "figures/class_distribution.png": "class_distribution.png",
        "figures/samples.png": "samples.png",
        "figures/leakage_pairs.png": "leakage_pairs.png",
        "results/B0_seed0/learning_curves.png": "b0_learning_curves.png",
        "results/B0_seed0/confusion_matrix.png": "b0_confusion.png",
        "results/B0_seed0/reliability.png": "b0_reliability.png",
        "results/B1_focal_seed0/reliability.png": "b1focal_reliability.png",
        "results/B1_wce_seed0/confusion_matrix.png": "b1wce_confusion.png",
    }
    for src, dst in pairs.items():
        if os.path.exists(src):
            shutil.copy(src, os.path.join(FIG_DIR, dst))
        else:
            print("missing figure:", src)


def _write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("% generated by make_report_assets.py, do not edit by hand\n")
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


def build_all():
    models = ["B0", "B1_focal", "B1_wce"]
    make_classcount_table(f"{TAB_DIR}/baseline_classcounts.tex")
    make_ladder_table(models, f"{TAB_DIR}/baseline_ladder.tex",
                      "Validation results of the baseline and the two imbalance losses "
                      "(mean $\\pm$ std over seeds 0--2, best epoch by validation macro-F1). "
                      "$\\downarrow$ = lower is better.", "tab:ladder")
    make_perclass_table(models, f"{TAB_DIR}/baseline_perclass.tex")
    make_predcount_table(models, f"{TAB_DIR}/baseline_predcounts.tex")
    copy_figures()
    # one zip with tables/ and figures/ at the top level, same layout as the Overleaf project
    shutil.make_archive("overleaf_report_assets", "zip", OUT_DIR)
    print("wrote overleaf_report_assets.zip")


if __name__ == "__main__":
    build_all()
