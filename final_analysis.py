"""
final_analysis.py
Every test-set number, table and figure, computed from
the SAVED test logits (results/test/*.npy) and the FROZEN
configs/final_system.yaml. No GPU, no model, no decision is made here, so it
can be re-run as often as needed without "using the test set again".

    import final_analysis as fa
    fa.run_all()

Outputs
  results/final_test_results.csv       main table, one row per model (mean, std over seeds)
  results/test_analysis/*.csv / *.json       per-seed rows, bootstrap, system, conformal, difficult cases
  tables/*.tex                      LaTeX tables for the report
  figures/*_test.png                confusion matrices, risk-coverage, set sizes, difficult cases
"""

import json
import os
import re

import numpy as np
import pandas as pd
import yaml

import evaluate as ev
import reliability as rl

TEST_DIR = "results/test"
OUT = "results/test_analysis"
FINAL = "configs/final_system.yaml"
NAMES = ev.SHORT_NAMES

LADDER = [  # (row label, model id in results/test, seeds for the mean +- std)
    ("B0 baseline CNN", "B0", [0, 1, 2]),
    ("B1 + focal loss", "B1_focal", [0, 1, 2]),
    ("B1 + weighted CE", "B1_wce", [0, 1, 2]),
    ("B2a ResNet-18 frozen", "B2a", [0, 1, 2]),
    ("B2a+ frozen, MLP head", "B2a_mlp", [0, 1, 2]),
    ("B2b ResNet-18 fine-tuned", "B2b", [0, 1, 2]),
    ("B3 fine-tuned + augmentation", "B3", [0, 1, 2]),
    ("B3 (5 seeds)", "B3", [0, 1, 2, 3, 4]),
    ("DeiT-small (extra, 1 seed)", "B3_vit", [0]),
    ("B4 = B3 + temperature", "B4", [0, 1, 2]),
    ("B4 (5 seeds)", "B4", [0, 1, 2, 3, 4]),
    ("B5 MC dropout + T (5 seeds)", "B5_mcd", [0, 1, 2, 3, 4]),
    ("B5 deep ensemble (5x B3) + T", "B5_ens", [0]),
]
MAIN_METRICS = ["acc", "bal_acc", "macro_f1", "recall_mel", "recall_bcc", "recall_akiec",
                "mal_as_benign", "macro_auroc", "ece", "nll", "brier", "aurc"]


# ------------------------------------------------------------------ loading

def load_all():
    """All test probabilities, built from raw logits + the frozen config."""
    cfg = yaml.safe_load(open(FINAL))
    y = np.load(os.path.join(TEST_DIR, "labels.npy"))
    P = {"cfg": cfg, "labels": y, "runs": {}}

    def raw(run):
        p = os.path.join(TEST_DIR, f"{run}.npy")
        return ev.softmax(np.load(p).astype(np.float64)) if os.path.exists(p) else None

    for mid in ["B0", "B0_indep", "B1_focal", "B1_wce", "B2a", "B2a_mlp", "B2b", "B3", "B3_vit"]:
        for s in range(5):
            p = raw(f"{mid}_seed{s}")
            if p is not None:
                P["runs"][(mid, s)] = p
    # B4: each B3 seed with its own validation temperature
    for s, t in cfg["b4_temperature_per_seed"].items():
        z = np.load(os.path.join(TEST_DIR, f"B3_seed{int(s)}.npy")).astype(np.float64)
        P["runs"][("B4", int(s))] = ev.softmax(z / t)
    # B5 ensemble: average members, one temperature
    members = np.stack([P["runs"][("B3", s)] for s in range(5)])
    P["ens_members"] = members
    P["runs"][("B5_ens", 0)] = rl.scale_probs(members.mean(0), cfg["ensemble_temperature"])
    # B5 MC dropout, every seed
    mcd_passes = {}
    for s, t in cfg.get("mcd_temperature_per_seed", {}).items():
        f = os.path.join(TEST_DIR, f"B3_seed{int(s)}_mcd.npy")
        if os.path.exists(f):
            mcd_passes[int(s)] = np.load(f).astype(np.float64)
            P["runs"][("B5_mcd", int(s))] = rl.scale_probs(mcd_passes[int(s)].mean(0), t)
    # the final system
    if cfg["method"] == "ensemble":
        P["final"], P["final_members"] = P["runs"][("B5_ens", 0)], members
    else:
        P["final"], P["final_members"] = P["runs"][("B5_mcd", 0)], mcd_passes[0]
    P["final_action"] = rl.decide(P["final"], cfg["tau_malignant"], cfg["tau_conf"], cfg["uncertainty_score"])
    return P


def seeds_of(P, mid, seeds):
    return [P["runs"][(mid, s)] for s in seeds if (mid, s) in P["runs"]]


def metrics_of(p, y):
    m = ev.compute_metrics(rl.probs_to_logits(p), y)
    m["aurc"] = rl.aurc(p, y, "msp")
    return m


def fmt(vals, d=3):
    vals = [v for v in vals if not np.isnan(v)]
    if not vals:
        return "-"
    return f"{np.mean(vals):.{d}f}" if len(vals) == 1 else f"{np.mean(vals):.{d}f} $\\pm$ {np.std(vals, ddof=1):.{d}f}"


METRIC_NAMES = {"bal_acc": "balanced accuracy", "macro_f1": "macro-F1", "recall_mel": "melanoma recall",
                "mal_as_benign": "malignant$\\to$benign", "ece": "ECE", "nll": "NLL", "aurc": "AURC"}


def write_tex(df, name, caption, label):
    os.makedirs("tables", exist_ok=True)
    tex = df.to_latex(index=False, escape=False, float_format="%.3f", column_format="l" + "r" * (df.shape[1] - 1))
    # compact "mean +- std" (.663 with a small +-.010), and shrink only if wider than the page
    tex = re.sub(r"\b0?([1-9]?\.\d{3}) \$\\pm\$ 0(\.\d{3})", r"$\1_{\\pm\2}$", tex)
    open(f"tables/{name}.tex", "w").write(
        f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\small\n"
        f"\\begin{{adjustbox}}{{max width=\\textwidth}}\n{tex}\\end{{adjustbox}}\n\\end{{table}}\n")


# --------------------------------------------------------------- Step 4

def main_table(P):
    y = P["labels"]
    rows, tex_rows, seed_rows = [], [], []
    for label, mid, seeds in LADDER:
        ps = seeds_of(P, mid, seeds)
        if not ps:
            continue
        ms = [metrics_of(p, y) for p in ps]
        for s, m in zip([s for s in seeds if (mid, s) in P["runs"]], ms):
            seed_rows.append({"model_id": mid, "seed": s, **{k: m[k] for k in MAIN_METRICS}})
        row = {"model": label, "model_id": mid, "n_seeds": len(ps)}
        for k in MAIN_METRICS:
            v = [m[k] for m in ms]
            row[f"{k}_mean"] = float(np.mean(v))
            row[f"{k}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
        rows.append(row)
        tex_rows.append({"Model": label, "Acc": fmt([m["acc"] for m in ms]),
                         "Bal.acc": fmt([m["bal_acc"] for m in ms]), "Macro-F1": fmt([m["macro_f1"] for m in ms]),
                         "Rec mel": fmt([m["recall_mel"] for m in ms]), "Rec bcc": fmt([m["recall_bcc"] for m in ms]),
                         "Rec akiec": fmt([m["recall_akiec"] for m in ms]),
                         "Mal$\\to$ben": fmt([m["mal_as_benign"] for m in ms]),
                         "ECE": fmt([m["ece"] for m in ms]), "NLL": fmt([m["nll"] for m in ms]),
                         "AURC": fmt([m["aurc"] for m in ms])})
    df = pd.DataFrame(rows)
    df.to_csv("results/final_test_results.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(OUT, "test_per_seed.csv"), index=False)
    write_tex(pd.DataFrame(tex_rows), "test_main",
              "Test set (1,512 images), mean $\\pm$ std over seeds. Thresholds and temperatures were fixed on "
              "validation before the test set was opened. AURC uses the maximum probability as confidence.",
              "tab:test_main")
    return df


def bootstrap_tables(P):
    y = P["labels"]
    pairs = [("B0 vs B3", seeds_of(P, "B0", [0, 1, 2]), seeds_of(P, "B3", [0, 1, 2])),
             ("B3 vs final system", seeds_of(P, "B3", [0, 1, 2]), P["final"]),
             ("B0 vs final system", seeds_of(P, "B0", [0, 1, 2]), P["final"])]
    rows = []
    for name, a, b in pairs:
        res = rl.paired_bootstrap(y, a, b)
        for k, r in res.items():
            rows.append({"comparison": name, "metric": k, "A": r["a"], "B": r["b"], "B_minus_A": r["diff"],
                         "diff_ci_low": r["diff_ci"][0], "diff_ci_high": r["diff_ci"][1],
                         "A_ci": r["a_ci"], "B_ci": r["b_ci"], "p_diff_le_0": r["p_le_0"],
                         "lower_is_better": k in rl.LOWER_IS_BETTER,
                         "significant": not (r["diff_ci"][0] <= 0 <= r["diff_ci"][1])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "bootstrap.csv"), index=False)
    tex = df[df.metric.isin(["bal_acc", "macro_f1", "recall_mel", "mal_as_benign", "ece", "nll", "aurc"])].copy()
    tex = pd.DataFrame({"Comparison (A vs B)": tex.comparison, "Metric": tex.metric.map(METRIC_NAMES),
                        "A": tex.A.map("{:.3f}".format), "B": tex.B.map("{:.3f}".format),
                        "B$-$A [95\\% CI]": [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d, lo, hi in
                                             zip(tex.B_minus_A, tex.diff_ci_low, tex.diff_ci_high)]})
    write_tex(tex, "bootstrap", "Paired bootstrap on the test set (1,000 resamples). A CI that excludes 0 "
              "is a difference larger than resampling noise. For ECE, NLL, AURC and malignant$\\to$benign, "
              "lower is better.", "tab:bootstrap")
    return df


def confusion_figure(P):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    y = P["labels"]

    def norm_cm(p):
        cm = confusion_matrix(y, p.argmax(1), labels=list(range(7))).astype(float)
        return cm / np.maximum(cm.sum(1, keepdims=True), 1)
    b0 = np.mean([norm_cm(p) for p in seeds_of(P, "B0", [0, 1, 2])], axis=0)
    fin = norm_cm(P["final"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, cm, t in [(axes[0], b0, "B0 baseline (mean of seeds 0-2)"), (axes[1], fin, "Final system (ensemble + T)")]:
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(7)); ax.set_xticklabels(NAMES); ax.set_yticks(range(7)); ax.set_yticklabels(NAMES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{t}\n(rows = recall)", fontsize=10)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    fig.tight_layout(); fig.savefig("figures/confusion_B0_vs_final_test.png", dpi=200); plt.close(fig)


# ------------------------------------------------------- decision layer

def decision_layer(P):
    y, cfg, p, act = P["labels"], P["cfg"], P["final"], P["final_action"]
    kind = cfg["uncertainty_score"]
    sysm = rl.system_metrics(p, y, act)
    # bootstrap CIs of the system numbers
    rng = np.random.default_rng(0)
    boots = []
    for idx in rng.integers(0, len(y), size=(1000, len(y))):
        boots.append(rl.system_metrics(p[idx], y[idx], act[idx]))
    for k in ["malignant_caught", "malignant_safe", "malignant_auto_cleared", "false_alarm_rate",
              "deferral_rate", "auto_rate", "auto_acc"]:
        v = np.array([b[k] for b in boots])
        sysm[k + "_ci"] = np.nanpercentile(v, [2.5, 97.5]).tolist()
    sysm["validation"] = cfg["validation_system_metrics"]
    sysm["malignant_threshold_info"] = cfg["malignant_threshold_info"]
    json.dump(sysm, open(os.path.join(OUT, "system_test.json"), "w"), indent=2)

    # accuracy and malignant recall at 100/90/80 % coverage
    curves = {"B0 seed 0": P["runs"][("B0", 0)], "B3 seed 0": P["runs"][("B3", 0)],
              "B4 seed 0": P["runs"][("B4", 0)], "B5 MC dropout seed 0": P["runs"].get(("B5_mcd", 0)),
              "B5 ensemble + T (final)": P["runs"][("B5_ens", 0)]}
    curves = {k: v for k, v in curves.items() if v is not None}
    rows = []
    for name, q in curves.items():
        for c in (1.0, 0.9, 0.8):
            m = rl.metrics_at_coverage_safe(q, y, c, kind)
            rows.append({"model": name, "coverage": c, "acc": m["acc"],
                         "malignant_recall_strict": m["malignant_recall"],
                         "malignant_safe": m["malignant_safe"], "n_deferred": m["n_deferred"]})
    cov = pd.DataFrame(rows)
    cov.to_csv(os.path.join(OUT, "coverage_table.csv"), index=False)
    piv = cov.pivot(index="model", columns="coverage", values=["acc", "malignant_recall_strict", "malignant_safe"])
    piv.columns = [f"{a} @{int(c * 100)}%" for a, c in piv.columns]
    t = piv.reset_index().round(3)
    t.columns = [c.replace("malignant_recall_strict", "strict").replace("malignant_safe", "safe")
                 .replace("%", "\\%") for c in t.columns]
    write_tex(t, "coverage", "Test accuracy and malignant recall when only the most confident 100/90/80\\% "
              "are answered. Strict = malignant lesions caught by the model; safe = caught or deferred to a doctor.", "tab:coverage")
    rl.plot_risk_coverage_scores(curves, y, "figures/risk_coverage_test.png",
                                 f"Risk-coverage, test set (confidence = {kind})", kind)
    return sysm


def conformal(P):
    y, cfg, p = P["labels"], P["cfg"], P["final"]
    lac = rl.lac_sets(p, cfg["conformal_q_lac"])
    aps = rl.aps_sets(p, cfg["conformal_q_aps"])
    res = {"alpha": cfg["conformal_alpha"], "LAC": rl.set_metrics(lac, y), "APS": rl.set_metrics(aps, y)}
    size = lac.sum(1)
    correct = p.argmax(1) == y
    res["LAC"]["accuracy_by_set_size"] = {int(k): float(correct[size == k].mean()) for k in np.unique(size)}
    res["LAC"]["count_by_set_size"] = {int(k): int((size == k).sum()) for k in np.unique(size)}
    res["class_mix_val_vs_test"] = {"note": "conformal coverage assumes val and test are exchangeable",
                                    "test_share": (np.bincount(y, minlength=7) / len(y)).round(4).tolist()}
    json.dump(res, open(os.path.join(OUT, "conformal_test.json"), "w"), indent=2)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ks = sorted(res["LAC"]["count_by_set_size"])
    ax.bar(ks, [res["LAC"]["count_by_set_size"][k] for k in ks])
    for k in ks:
        ax.text(k, res["LAC"]["count_by_set_size"][k], f"acc {res['LAC']['accuracy_by_set_size'][k]:.2f}",
                ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("size of the 90% prediction set (number of possible diagnoses)")
    ax.set_ylabel("test images")
    ax.set_title(f"Conformal sets (LAC): coverage {res['LAC']['coverage']:.3f}", fontsize=9)
    fig.tight_layout(); fig.savefig("figures/conformal_set_sizes_test.png", dpi=200); plt.close(fig)
    return res


# ---------------------------------------------------------- Step 5

def _subset_metrics(p_list, y, mask):
    p_list = p_list if isinstance(p_list, list) else [p_list]
    out = {}
    for k, fn in [("acc", rl.m_acc), ("bal_acc", rl.m_bal_acc), ("mal_recall", rl.m_mal_recall)]:
        out[k] = float(np.nanmean([fn(p[mask], y[mask]) for p in p_list]))
    return out


def difficult_cases(P):
    y = P["labels"]
    fin = P["final"]
    b0 = seeds_of(P, "B0", [0, 1, 2])
    b0i = seeds_of(P, "B0_indep", [3, 4])
    b3 = seeds_of(P, "B3", [0, 1, 2])
    res = {}

    # (a) class-defined: per-class recall with bootstrap CIs, and the mel/nv/bkl trio
    rows = []
    for c, name in enumerate(NAMES):
        def rec(p, yy, c=c):
            m = yy == c
            return float((p.argmax(1)[m] == c).mean()) if m.any() else float("nan")
        r = rl.paired_bootstrap(y, b0, fin, {"recall": rec})["recall"]
        rows.append({"class": name, "n_test": int((y == c).sum()), "B0": r["a"],
                     "B3": float(np.mean([rec(p, y) for p in b3])), "final": r["b"],
                     "final_minus_B0": r["diff"], "diff_ci": r["diff_ci"]})
    res["per_class_recall"] = rows
    trio = np.isin(y, [0, 1, 4])
    res["mel_nv_bkl_trio"] = {
        "n": int(trio.sum()),
        "B0_acc": float(np.mean([(p.argmax(1)[trio] == y[trio]).mean() for p in b0])),
        "final_acc": float((fin.argmax(1)[trio] == y[trio]).mean()),
        "final_mel_called_nv_or_bkl": float(np.isin(fin.argmax(1)[y == 0], [1, 4]).mean()),
        "B0_mel_called_nv_or_bkl": float(np.mean([np.isin(p.argmax(1)[y == 0], [1, 4]).mean() for p in b0])),
    }

    # (b) baseline-defined, with the INDEPENDENT baseline (B0 seeds 3-4)
    D = rl.baseline_difficult(b0, y)
    E = ~D
    res["baseline_difficult"] = {"n_difficult": int(D.sum()), "share": float(D.mean()),
                                 "per_class_difficult": np.bincount(y[D], minlength=7).tolist()}
    tab = []
    for name, pl in [("B0 seeds 0-2 (defines the subset: circular)", b0),
                     ("B0_indep seeds 3-4 (fair baseline)", b0i), ("B3 seeds 0-2", b3), ("final system", fin)]:
        if isinstance(pl, list) and not pl:
            continue
        tab.append({"model": name, **{f"difficult_{k}": v for k, v in _subset_metrics(pl, y, D).items()},
                    **{f"easy_{k}": v for k, v in _subset_metrics(pl, y, E).items()}})
    res["baseline_difficult"]["table"] = tab
    base = b0i if b0i else b0
    res["baseline_difficult"]["baseline_used_for_gain"] = "B0_indep" if b0i else "B0 seeds 0-2 (B0_indep missing!)"
    # gain on difficult vs gain on easy, with a paired bootstrap of the difference-in-differences
    rng = np.random.default_rng(0)
    gains = []
    for idx in rng.integers(0, len(y), size=(1000, len(y))):
        yy, d = y[idx], D[idx]
        g_d = rl.m_bal_acc(fin[idx][d], yy[d]) - np.nanmean([rl.m_bal_acc(p[idx][d], yy[d]) for p in base])
        g_e = rl.m_bal_acc(fin[idx][~d], yy[~d]) - np.nanmean([rl.m_bal_acc(p[idx][~d], yy[~d]) for p in base])
        gains.append((g_d, g_e, g_d - g_e))
    g = np.array(gains)
    res["baseline_difficult"]["bal_acc_gain_difficult_ci"] = np.nanpercentile(g[:, 0], [2.5, 97.5]).tolist()
    res["baseline_difficult"]["bal_acc_gain_easy_ci"] = np.nanpercentile(g[:, 1], [2.5, 97.5]).tolist()
    res["baseline_difficult"]["gain_difficult_minus_easy_ci"] = np.nanpercentile(g[:, 2], [2.5, 97.5]).tolist()
    res["baseline_difficult"]["bal_acc_gain_difficult"] = float(
        rl.m_bal_acc(fin[D], y[D]) - np.nanmean([rl.m_bal_acc(p[D], y[D]) for p in base]))
    res["baseline_difficult"]["bal_acc_gain_easy"] = float(
        rl.m_bal_acc(fin[E], y[E]) - np.nanmean([rl.m_bal_acc(p[E], y[E]) for p in base]))

    # (c) uncertainty-defined: the 10% least confident test images
    kind = P["cfg"]["uncertainty_score"]
    U = rl.top_uncertain(fin, 0.10, kind)
    err = fin.argmax(1) != y
    res["uncertainty_top10"] = {
        "n": int(U.sum()), "errors_total": int(err.sum()), "errors_inside": int((err & U).sum()),
        "share_of_errors_inside": float((err & U).sum() / max(err.sum(), 1)),
        "acc_inside": float((~err[U]).mean()), "acc_outside": float((~err[~U]).mean()),
        "malignant_share_inside": float(np.isin(y[U], rl.MALIGNANT).mean()),
        "baseline_difficult_share_inside": float(D[U].mean()),
        "lac_mean_set_size_inside": float(rl.lac_sets(fin, P["cfg"]["conformal_q_lac"])[U].sum(1).mean()),
        "lac_mean_set_size_outside": float(rl.lac_sets(fin, P["cfg"]["conformal_q_lac"])[~U].sum(1).mean()),
    }
    json.dump(res, open(os.path.join(OUT, "difficult_cases.json"), "w"), indent=2, default=float)

    t = pd.DataFrame([{"Class": r["class"], "n": r["n_test"], "B0": f"{r['B0']:.3f}", "B3": f"{r['B3']:.3f}",
                       "Final": f"{r['final']:.3f}",
                       "Final$-$B0 [95\\% CI]": f"{r['final_minus_B0']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]"}
                      for r in rows])
    write_tex(t, "per_class", "Per-class test recall (B0 and B3: mean of seeds 0--2). Rare classes df and vasc "
              "have 44 and 35 test images (1 and 3 in validation).", "tab:perclass_test")
    tb = pd.DataFrame(tab)
    tb.columns = [c.replace("_", " ") for c in tb.columns]
    tb["model"] = tb["model"].str.replace("_", "\\_")
    write_tex(tb.round(3), "baseline_difficult",
              f"Baseline-difficult test images ({int(D.sum())} of {len(y)}) and the rest. B0 seeds 0--2 define the "
              "subset, so their score on it is low by construction; B0 seeds 3--4 are the fair baseline.",
              "tab:difficult")
    return res


def run_all():
    os.makedirs(OUT, exist_ok=True)
    P = load_all()
    print("== main table"); mt = main_table(P)
    print(mt[["model", "acc_mean", "bal_acc_mean", "macro_f1_mean", "recall_mel_mean",
              "mal_as_benign_mean", "ece_mean", "nll_mean", "aurc_mean"]].round(3).to_string(index=False))
    print("== bootstrap"); bt = bootstrap_tables(P)
    print(bt[bt.metric.isin(["bal_acc", "macro_f1", "recall_mel", "ece", "aurc"])][
        ["comparison", "metric", "A", "B", "B_minus_A", "diff_ci_low", "diff_ci_high"]].round(3).to_string(index=False))
    confusion_figure(P)
    print("== decision layer"); s = decision_layer(P)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()
           if not isinstance(v, (dict, list))})
    print("== conformal"); c = conformal(P)
    print({k: c["LAC"][k] for k in ("coverage", "mean_size", "singleton_rate")})
    print("== difficult cases"); d = difficult_cases(P)
    print(json.dumps({k: v for k, v in d["baseline_difficult"].items() if k != "table"}, indent=1, default=float))
    print(json.dumps(d["uncertainty_top10"], indent=1))
    return P
