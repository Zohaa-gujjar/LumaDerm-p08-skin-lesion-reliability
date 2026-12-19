"""
make_ablation_tables.py
Tables for the report from results/results.csv.  Written by Moteba.

    import make_ablation_tables as t
    t.ablation_table()      # B0 -> B3 rows, mean +- std over seeds 0-2  (validation)
    t.tuning_table()        # EVERY tuning run (not only the best)
    t.params_table()        # trainable vs total parameters of each model

Each function returns a pandas DataFrame and writes a LaTeX file (booktabs)
into tables/, ready for \\input{tables/...} in Overleaf, plus a .csv copy.
Numbers are never typed by hand: they all come from results.csv.
"""
import json
import os
import re

import numpy as np
import pandas as pd

METRICS = [("val_acc", "Acc"), ("val_bal_acc", "Bal.acc"), ("val_macro_f1", "Macro-F1"),
           ("val_ece", "ECE"), ("recall_mel", "Rec. mel"), ("recall_bcc", "Rec. bcc"),
           ("recall_akiec", "Rec. akiec")]

# rows of the ablation ladder in the order of the work division
LADDER = [("B0", "B0  baseline CNN, CE"),
          ("B1_focal", "B1  baseline + focal"),
          ("B1_wce", "B1  baseline + weighted CE"),
          ("B2a", "B2a  ResNet-18 frozen (linear head)"),
          ("B2a_mlp", "B2a+ ResNet-18 frozen (MLP head)"),
          ("B2b", "B2b  ResNet-18 fine-tuned"),
          ("B3", "B3  fine-tuned + augmentation (final recipe)")]


def _load(path="results/results.csv"):
    return pd.read_csv(path)


def _fmt(mean, std, n):
    return f"{mean:.3f}" if n < 2 or np.isnan(std) else f"{mean:.3f} $\\pm$ {std:.3f}"


def _write(df, name, caption, label, out_dir="tables"):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, name + ".csv"), index=False)
    tex = df.to_latex(index=False, escape=False, float_format="%.3f", column_format="l" + "r" * (df.shape[1] - 1))
    # compact "mean +- std" (.663 with a small +-.010), and shrink only if wider than the page
    tex = re.sub(r"\b0?([1-9]?\.\d{3}) \$\\pm\$ 0(\.\d{3})", r"$\1_{\\pm\2}$", tex)
    wrapped = (f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
               f"\\small\n\\begin{{adjustbox}}{{max width=\\textwidth}}\n{tex}\\end{{adjustbox}}\n\\end{{table}}\n")
    open(os.path.join(out_dir, name + ".tex"), "w").write(wrapped)


def ablation_table(seeds=(0, 1, 2), results_path="results/results.csv", out_dir="tables"):
    """Mean +- std over `seeds` (default 0-2, as the work division says) for each rung."""
    df = _load(results_path)
    df = df[df["seed"].isin(seeds)]
    rows = []
    for mid, label in LADDER:
        sub = df[df["model_id"] == mid]
        if sub.empty:
            continue
        row = {"Model": label, "n": len(sub)}
        for col, name in METRICS:
            row[name] = _fmt(sub[col].mean(), sub[col].std(ddof=1), len(sub)) if col in sub else "-"
        rows.append(row)
    out = pd.DataFrame(rows)
    _write(out, "ablation_B0_B3",
           "Ablation ladder on the validation set (mean $\\pm$ std over seeds 0--2). "
           "Validation has only 193 images (1 df, 3 vasc, 8 akiec), so differences of a few "
           "points are within noise.", "tab:ablation", out_dir)
    return out


def tuning_table(results_path="results/results.csv", out_dir="tables"):
    """Every B3 tuning run, one row per run, nothing hidden."""
    df = _load(results_path)
    df = df[df["model_id"].str.startswith("B3t_")].sort_values(["model_id", "seed"])
    cols = ["model_id", "seed"] + [c for c, _ in METRICS if c in df.columns]
    out = df[cols].round(3).rename(columns={"model_id": "Run", "seed": "Seed",
                                             **{c: n for c, n in METRICS}})
    out["Run"] = out["Run"].str.replace("_", "\\_", regex=False)
    _write(out, "tuning_runs", "All B3 tuning runs (validation set). The final recipe was chosen by "
           "the rule in Section~\\ref{sec:setup}, not by looking at the best single run.", "tab:tuning", out_dir)
    return out


def params_table(configs_dir="configs", out_dir="tables"):
    """Trainable and total parameters, from the saved run configs (seed 0)."""
    rows = []
    for mid, label in LADDER:
        p = os.path.join(configs_dir, f"{mid}_seed0.json")
        if os.path.exists(p):
            c = json.load(open(p))
            rows.append({"Model": label, "Trainable": f"{c['n_parameters']:,}",
                         "Total": f"{c.get('n_parameters_total', c['n_parameters']):,}"})
    out = pd.DataFrame(rows)
    _write(out, "parameters", "Parameter counts. For frozen models only the head is trained.",
           "tab:params", out_dir)
    return out
