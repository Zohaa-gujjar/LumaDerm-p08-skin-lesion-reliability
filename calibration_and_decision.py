"""
calibration_and_decision.py
Validation stage: B4 (temperature scaling), B5 (ensemble vs MC
dropout), B6 (decision layer), all on the VALIDATION set, and the frozen
configs/final_system.yaml that the test script and the demo read.

    python calibration_and_decision.py            # full run; needs the MC-dropout files from Kaggle
    python calibration_and_decision.py --preview  # B4 + ensemble only, writes to results/preview/
                                     # (does NOT write final_system.yaml)

Inputs (all saved files, no GPU, no images):
    results/<run>/val_logits.npy + labels.npy         (from training)
    results/B3_seed{s}/val_mcd_probs.npy  (30,193,7)   (gpu_evaluation.stage_mcd_val)
Rules: configs/p3_rules.yaml (fixed before any number was computed).
Outputs:
    configs/final_system.yaml, configs/method_decisions.json
    results/B4_seed*/, results/B5_ens_seed0/, results/B5_mcd_seed*/  (val_logits.npy = calibrated log-probs)
    rows in results/results.csv (B4, B5_ens, B5_mcd; skipped if already there)
    results/validation/*.csv, figures/*.png
"""

import argparse
import datetime
import hashlib
import json
import os

import numpy as np
import pandas as pd
import yaml

import evaluate as ev
import reliability as rl

SEEDS5 = [0, 1, 2, 3, 4]
RULES = "configs/p3_rules.yaml"
FINAL = "configs/final_system.yaml"
DECISIONS = "configs/method_decisions.json"
MCD_FILE = "results/B3_seed{s}/val_mcd_probs.npy"
TIE = 0.005


# ------------------------------------------------------------------ helpers

def load_val(run):
    d = os.path.join("results", run)
    return np.load(os.path.join(d, "val_logits.npy")), np.load(os.path.join(d, "labels.npy"))


def row_metrics(probs, labels):
    """compute_metrics on probabilities (via log-probs) + AURC with both scores."""
    m = ev.compute_metrics(rl.probs_to_logits(probs), labels)
    m["aurc_msp"] = rl.aurc(probs, labels, "msp")
    m["aurc_entropy"] = rl.aurc(probs, labels, "entropy")
    return m


SUMMARY_KEYS = ["acc", "bal_acc", "macro_f1", "recall_mel", "recall_bcc", "recall_akiec",
                "mal_as_benign", "macro_auroc", "ece", "nll", "brier", "aurc_msp", "aurc_entropy"]


def summary_row(name, m, **extra):
    return {"model": name, **{k: m[k] for k in SUMMARY_KEYS}, **extra}


def save_run(run, probs, labels, model_id, description, seed, notes, log=True):
    """Save calibrated log-probs as val_logits.npy (so every existing tool
    works on them) and append one results.csv row unless it exists.
    log=False (preview) writes nothing at all."""
    if not log:
        return
    d = os.path.join("results", run)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "val_logits.npy"), rl.probs_to_logits(probs).astype(np.float32))
    np.save(os.path.join(d, "labels.npy"), labels)
    df = pd.read_csv("results/results.csv")
    if ((df["model_id"] == model_id) & (df["seed"] == seed)).any():
        return
    ev.log_result(model_id, description, seed, ev.compute_metrics(rl.probs_to_logits(probs), labels), notes)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------- stages

def stage_b4(labels_ref, out, log):
    """Temperature scaling of each B3 seed. Accuracy must not change."""
    rows, temps, probs = [], {}, {}
    for s in SEEDS5:
        z, y = load_val(f"B3_seed{s}")
        assert (y == labels_ref).all()
        t = rl.fit_temperature(z, y)
        before, after = ev.softmax(z), ev.softmax(rl.scale_logits(z, t))
        # the argmax cannot move: dividing all 7 scores by the same T > 0 keeps their order
        assert (before.argmax(1) == after.argmax(1)).all(), "temperature scaling changed a prediction"
        mb, ma = row_metrics(before, y), row_metrics(after, y)
        temps[s], probs[s] = t, after
        rows.append(summary_row(f"B3 seed {s}", mb, T=1.0))
        rows.append(summary_row(f"B4 seed {s}", ma, T=t))
        save_run(f"B4_seed{s}", after, y, "B4", "B3 + temperature scaling (T fitted on val NLL)", s,
                 f"T={t:.4f}", log)
        if s == 0:
            rl.plot_reliability_pair(before, after, y, f"B3 seed 0, validation: temperature scaling, T = {t:.2f}",
                                     "figures/reliability_B3_vs_B4_seed0.png")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "B4_temperature.csv"), index=False)
    return temps, probs, df


def stage_b5(labels, out, log, preview):
    """Deep ensemble vs MC dropout, then the pre-registered choice."""
    y = labels
    member_logits = [load_val(f"B3_seed{s}")[0] for s in SEEDS5]
    member_probs = np.stack([ev.softmax(z) for z in member_logits])         # (5, N, 7)
    ens_raw = member_probs.mean(0)
    t_ens = rl.fit_temperature(rl.probs_to_logits(ens_raw), y)
    ens = rl.scale_probs(ens_raw, t_ens)
    m_ens = row_metrics(ens, y)
    m_ens["mi_mean"] = float(rl.mutual_information(member_probs).mean())
    rows = [summary_row("B5 ensemble (5x B3), before T", row_metrics(ens_raw, y), T=1.0),
            summary_row("B5 ensemble (5x B3) + T", m_ens, T=t_ens)]
    save_run("B5_ens_seed0", ens, y, "B5_ens", "deep ensemble of B3 seeds 0-4 + temperature", 0,
             f"T={t_ens:.4f}; 'seed 0' = the one ensemble", log)
    rl.plot_reliability_pair(ens_raw, ens, y, f"Ensemble of 5 B3 models, validation: T = {t_ens:.2f}",
                             "figures/reliability_ensemble.png")

    have_mcd = all(os.path.exists(MCD_FILE.format(s=s)) for s in SEEDS5)
    mcd, mcd_rows, t_mcd = {}, [], {}
    if have_mcd:
        for s in SEEDS5:
            passes = np.load(MCD_FILE.format(s=s)).astype(np.float64)      # (30, N, 7)
            raw = passes.mean(0)
            t = rl.fit_temperature(rl.probs_to_logits(raw), y)
            p = rl.scale_probs(raw, t)
            m = row_metrics(p, y)
            m["mi_mean"] = float(rl.mutual_information(passes).mean())
            mcd[s], t_mcd[s] = p, t
            mcd_rows.append(summary_row(f"B5 MC dropout seed {s} + T", m, T=t, mi_mean=m["mi_mean"]))
            save_run(f"B5_mcd_seed{s}", p, y, "B5_mcd", "MC dropout (30 passes) on B3 + temperature", s,
                     f"T={t:.4f}", log)
        rows += mcd_rows
    elif not preview:
        raise FileNotFoundError("MC dropout files missing: run gpu_evaluation.stage_mcd_val() on Kaggle first")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "B5_ensemble_vs_mcdropout.csv"), index=False)

    # ---- the pre-registered choice (configs/p3_rules.yaml) ----
    decision = {"decision": "B5 uncertainty method", "rule": "lower val AURC (entropy); tie <= 0.005 -> "
                "lower val NLL; second tie -> ensemble"}
    a_ens = m_ens["aurc_entropy"]
    if have_mcd:
        a_mcd = float(np.mean([r["aurc_entropy"] for r in mcd_rows]))
        n_ens, n_mcd = m_ens["nll"], float(np.mean([r["nll"] for r in mcd_rows]))
        if abs(a_ens - a_mcd) > TIE:
            method, why = ("ensemble", "AURC") if a_ens < a_mcd else ("mc_dropout", "AURC")
        elif abs(n_ens - n_mcd) > 1e-9:
            method, why = ("ensemble", "NLL (AURC tie)") if n_ens < n_mcd else ("mc_dropout", "NLL (AURC tie)")
        else:
            method, why = "ensemble", "second tie rule"
        decision.update(ensemble={"aurc_entropy": a_ens, "nll": n_ens},
                        mc_dropout_mean_of_5={"aurc_entropy": a_mcd, "nll": n_mcd},
                        winner=method, decided_by=why)
        # bootstrap CI of the AURC difference on validation (how sure is the choice?)
        rng = np.random.default_rng(0)
        diffs = []
        for idx in rng.integers(0, len(y), size=(1000, len(y))):
            d_mcd = np.mean([rl.aurc(mcd[s][idx], y[idx], "entropy") for s in SEEDS5])
            diffs.append(d_mcd - rl.aurc(ens[idx], y[idx], "entropy"))
        decision["aurc_diff_mcd_minus_ens_95ci"] = np.percentile(diffs, [2.5, 97.5]).tolist()
    else:
        method = "ensemble"
        decision.update(winner="ensemble (PREVIEW: MC dropout not computed yet)")
    print(f"[decision] B5 method: {decision['winner']}")

    final_probs = ens if method == "ensemble" else None          # MC-dropout system = per-seed, see below
    if method == "mc_dropout":
        # the MC-dropout system uses ONE model; the rules fix it to seed 0
        final_probs = mcd[0]
    info = {"method": method, "t_ens": t_ens, "t_mcd": t_mcd, "member_probs": member_probs}
    return final_probs, info, decision, df


def stage_b6(final_probs, labels, method, out, extra_curves):
    """Score choice, abstention threshold, malignancy flag, conformal sets."""
    y = labels
    a_msp, a_ent = rl.aurc(final_probs, y, "msp"), rl.aurc(final_probs, y, "entropy")
    if abs(a_msp - a_ent) > TIE:
        kind = "msp" if a_msp < a_ent else "entropy"
        why = "AURC"
    else:
        kind, why = "msp", "tie -> msp"
    score_decision = {"decision": "abstention score", "aurc_msp": a_msp, "aurc_entropy": a_ent,
                      "winner": kind, "decided_by": why}
    print(f"[decision] abstention score: {kind} ({why})")

    tau_conf = rl.abstention_threshold(final_probs, kind, 0.90)
    tau_mal, mal_info = rl.malignancy_threshold(final_probs, y, 0.90)
    q_lac = rl.lac_threshold(final_probs, y, 0.10)
    q_aps = rl.aps_threshold(final_probs, y, 0.10)
    action = rl.decide(final_probs, tau_mal, tau_conf, kind)
    sysm = rl.system_metrics(final_probs, y, action)
    lac = rl.set_metrics(rl.lac_sets(final_probs, q_lac), y)
    aps = rl.set_metrics(rl.aps_sets(final_probs, q_aps), y)

    # accuracy and malignant recall at 100 / 90 / 80 % coverage, every model
    cov_rows = []
    curves = {**extra_curves, "final": final_probs}
    for name, p in curves.items():
        for c in (1.0, 0.9, 0.8):
            m = rl.metrics_at_coverage_safe(p, y, c, kind)
            cov_rows.append({"model": name, "coverage": c, "acc": m["acc"],
                             "malignant_recall_strict": m["malignant_recall"],
                             "malignant_safe": m["malignant_safe"], "n_deferred": m["n_deferred"]})
    pd.DataFrame(cov_rows).to_csv(os.path.join(out, "B6_coverage_table.csv"), index=False)
    rl.plot_risk_coverage_scores(curves, y, "figures/risk_coverage_val.png",
                                 f"Risk-coverage, validation (confidence = {kind})", kind)
    pd.DataFrame([{**sysm, "tau_mal": tau_mal, "tau_conf": tau_conf, "score": kind}]).to_csv(
        os.path.join(out, "B6_system_val.csv"), index=False)
    return {"kind": kind, "tau_conf": tau_conf, "tau_mal": tau_mal, "mal_info": mal_info,
            "q_lac": q_lac, "q_aps": q_aps, "system_val": sysm, "lac_val": lac, "aps_val": aps,
            "score_decision": score_decision}


# --------------------------------------------------------------------- main

def run(preview=False, log=None):
    if log is None:
        log = not preview
    out = "results/preview" if preview else "results/validation"
    os.makedirs(out, exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    yaml.safe_load(open(RULES))                        # the rules must exist before anything runs
    _, labels = load_val("B3_seed0")

    temps, b4_probs, b4 = stage_b4(labels, out, log)
    final_probs, info, b5_decision, b5 = stage_b5(labels, out, log, preview)

    curves = {"B0 seed 0": ev.softmax(load_val("B0_seed0")[0]),
              "B3 seed 0": ev.softmax(load_val("B3_seed0")[0]),
              "B4 seed 0": b4_probs[0]}
    b6 = stage_b6(final_probs, labels, info["method"], out, curves)

    print(f"T per B3 seed: { {s: round(t, 3) for s, t in temps.items()} }  | ensemble T = {info['t_ens']:.3f}")
    print("validation system:", {k: round(v, 3) if isinstance(v, float) else v for k, v in b6["system_val"].items()})
    print(f"LAC sets: coverage {b6['lac_val']['coverage']:.3f}, mean size {b6['lac_val']['mean_size']:.2f} | "
          f"APS: coverage {b6['aps_val']['coverage']:.3f}, mean size {b6['aps_val']['mean_size']:.2f}")

    if preview:
        print(f"PREVIEW only: nothing frozen. Outputs in {out}/")
        return b4, b5, b6

    method = info["method"]
    final = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "rules_file": RULES, "rules_sha256": sha256(RULES),
        "classes": [c["short"] for c in json.load(open("classes.json"))],
        "malignant_classes": [0, 2, 3],
        "model_name": "resnet18_ft", "norm": "imagenet",
        "method": method,
        "members": [f"checkpoints/B3_seed{s}.pt" for s in (SEEDS5 if method == "ensemble" else [0])],
        "temperature": float(info["t_ens"] if method == "ensemble" else info["t_mcd"][0]),
        "mc_dropout_passes": 30 if method == "mc_dropout" else None,
        "b4_temperature_per_seed": {int(s): float(t) for s, t in temps.items()},
        "ensemble_temperature": float(info["t_ens"]),
        "mcd_temperature_per_seed": {int(s): float(t) for s, t in info["t_mcd"].items()},
        "uncertainty_score": b6["kind"],
        "tau_conf": b6["tau_conf"], "target_coverage": 0.90,
        "tau_malignant": b6["tau_mal"], "malignant_target_recall": 0.90,
        "malignant_threshold_info": b6["mal_info"],
        "conformal_alpha": 0.10, "conformal_q_lac": b6["q_lac"], "conformal_q_aps": b6["q_aps"],
        "decision_order": "suspicious > defer > auto",
        "validation_system_metrics": b6["system_val"],
        "gradcam_layer": "layer4 (gradcam.gradcam default)",
    }
    yaml.safe_dump(json.loads(json.dumps(final)), open(FINAL, "w"), sort_keys=False)
    json.dump([b5_decision, b6["score_decision"]], open(DECISIONS, "w"), indent=2)
    print(f"wrote {FINAL} and {DECISIONS}. COMMIT AND PUSH THEM BEFORE THE TEST RUN.")
    return b4, b5, b6


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    run(preview=ap.parse_args().preview)
