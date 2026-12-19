"""
transfer_experiments.py
All transfer-learning training runs, in order.  Written by Moteba.

    import transfer_experiments as transfer
    transfer.stage_b2a()          # Step 1  B2a (+ MLP head)    3 seeds each
    transfer.stage_b2b()          # Step 2  B2b                 3 seeds
    transfer.stage_b3_tuning()    # Step 3  4 controlled combinations, validation only;
                            #         also writes configs/B3_final.yaml
    transfer.stage_b3_final()     # Step 4  frozen recipe, seeds 0-4
    transfer.stage_vit()          # Step 5  optional DeiT-small, 1 seed

Three safety features, because Kaggle sessions can stop at any moment:
  * RESUME-SAFE: a run that already has a results.csv row AND a checkpoint is
    skipped, so re-running a stage never creates duplicate rows (docs/baseline_notes.md #8).
  * EVERY run is recorded (results.csv); the tuning table lists all of them.
  * Every choice (B2a vs B2b, which B3 loss) is made by a RULE FIXED BEFORE
    LOOKING AT THE NUMBERS, and the numbers behind it are saved to
    configs/model_selection_decisions.json, so the report can quote them.

Everything uses the validation set only. The test set is never loaded:
data.get_loaders(include_test=False) is the default and is not changed here.
"""

import copy
import json
import os

import numpy as np
import pandas as pd
import yaml

import train

RESULTS_CSV = "results/results.csv"
DECISIONS = "configs/model_selection_decisions.json"
MALIGNANT_RECALL = ["recall_mel", "recall_bcc", "recall_akiec"]

# ---------------------------------------------------------------- the recipes

COMMON = {"norm": "imagenet", "batch_size": 64, "loss": "ce", "augment": False}

B2A = {**COMMON, "model_id": "B2a", "model_name": "resnet18_frozen",
       "description": "ResNet-18 ImageNet, frozen backbone, Dropout+Linear head, CE",
       "epochs": 15, "lr": 1e-3}                                     # Adam, as in the work division

B2A_MLP = {**B2A, "model_id": "B2a_mlp", "model_name": "resnet18_frozen_mlp",
           "description": "ResNet-18 frozen, MLP head 512-256-7, CE"}

B2B = {**COMMON, "model_id": "B2b", "model_name": "resnet18_ft",
       "description": "ResNet-18 ImageNet, full fine-tuning, AdamW 2 LRs, cosine, CE",
       "epochs": 18, "optimizer": "adamw", "lr_backbone": 1e-4, "lr_head": 1e-3,
       "weight_decay": 1e-4, "scheduler": "cosine", "warmup_epochs": 1, "patience": 6}

# Rules fixed in advance (see the module docstring):
#   primary criterion  = highest mean validation macro-F1 over the seeds
#   tie rule           = if two candidates are within TIE_TOL macro-F1, prefer the one
#                        with the higher mean recall on melanoma/BCC/AKIEC (the
#                        safety-critical classes), because the validation set is tiny
#                        (193 images) and differences below ~0.01 are noise.
TIE_TOL = 0.01

B3_LOSSES = [                       # (suffix, loss name, short description)
    ("ce_aug", "ce", "cross-entropy"),                 # isolates the effect of augmentation vs B2b
    ("focal_aug", "focal", "focal loss (gamma=2)"),    # the chosen B1 loss
    ("wce_aug", "weighted_ce", "inverse-frequency weighted CE"),  # the other B1 loss
    ("la_aug", "logit_adjusted", "logit-adjusted CE (tau=1)"),
]


# ------------------------------------------------------------------- helpers

def _results():
    return pd.read_csv(RESULTS_CSV) if os.path.exists(RESULTS_CSV) else pd.DataFrame(
        columns=["model_id", "seed"])


def is_done(model_id, seed):
    """True if this run already has a results row and a checkpoint."""
    df = _results()
    has_row = ((df["model_id"] == model_id) & (df["seed"] == seed)).any()
    return bool(has_row and os.path.exists(f"checkpoints/{model_id}_seed{seed}.pt"))


def run(cfg, seeds):
    """Train cfg for each seed, skipping runs that are already finished."""
    for s in seeds:
        if is_done(cfg["model_id"], s):
            print(f"[skip] {cfg['model_id']}_seed{s} is already done")
            continue
        train.run_experiment({**cfg, "seed": s})


def summarise(model_ids, columns=None):
    """Mean and std over seeds for each model_id (rows of results.csv)."""
    df = _results()
    df = df[df["model_id"].isin(model_ids)]
    cols = columns or [c for c in ["val_acc", "val_bal_acc", "val_macro_f1", "val_ece"] +
                       MALIGNANT_RECALL if c in df.columns]
    g = df.groupby("model_id")[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out["n_seeds"] = df.groupby("model_id").size()
    return out.reindex([m for m in model_ids if m in out.index])


def choose(model_ids, why):
    """Apply the pre-fixed selection rule. Returns (winner, record).

    The record (all candidates' numbers + the rule) is appended to
    configs/model_selection_decisions.json for the report.
    """
    s = summarise(model_ids)
    s["malignant_recall_mean"] = s[[c + "_mean" for c in MALIGNANT_RECALL]].mean(axis=1)
    best_f1 = s["val_macro_f1_mean"].max()
    contenders = s[s["val_macro_f1_mean"] >= best_f1 - TIE_TOL]
    winner = contenders["malignant_recall_mean"].idxmax() if len(contenders) > 1 \
        else contenders.index[0]
    tie_used = len(contenders) > 1
    record = {"decision": why, "candidates": s.round(4).reset_index().to_dict("records"),
              "rule": f"highest mean val macro-F1; candidates within {TIE_TOL} of the best are "
                      f"ranked by mean malignant recall (mel, bcc, akiec)",
              "tie_rule_used": tie_used, "winner": winner}
    os.makedirs("configs", exist_ok=True)
    log = json.load(open(DECISIONS)) if os.path.exists(DECISIONS) else []
    log = [r for r in log if r["decision"] != why] + [record]       # re-running replaces, not duplicates
    json.dump(log, open(DECISIONS, "w"), indent=2)
    print(f"[decision] {why}: winner = {winner}"
          f"{' (tie rule used)' if tie_used else ''}")
    return winner, record


# ------------------------------------------------------------------- stages

def stage_b2a(seeds=(0, 1, 2), with_mlp=True):
    """Step 1: feature extraction. Frozen backbone, only the head is trained."""
    run(B2A, seeds)
    if with_mlp:
        run(B2A_MLP, seeds)               # "small extra": covers the MLP part of the course
    return summarise(["B2a", "B2a_mlp"] if with_mlp else ["B2a"])


def stage_b2b(seeds=(0, 1, 2)):
    """Step 2: full fine-tuning with two learning rates."""
    run(B2B, seeds)
    return summarise(["B2a", "B2b"])


def base_for_b3():
    """The better of B2a / B2b (decided by the rule), as a config."""
    winner, _ = choose(["B2a", "B2b"], "B3 starting point (B2a vs B2b)")
    return copy.deepcopy(B2B if winner == "B2b" else B2A)


def b3_candidates(base):
    """The four tuning configs: base recipe + augmentation, one loss each."""
    out = []
    for suffix, loss, text in B3_LOSSES:
        cfg = copy.deepcopy(base)
        cfg.update(model_id=f"B3t_{suffix}", loss=loss, augment=True,
                   description=f"{base['model_name']} + augmentation + {text} [tuning]")
        out.append(cfg)
    return out


def stage_b3_tuning(seeds=(0, 1)):
    """Step 3: four controlled combinations, validation only.

    Design: all four use the SAME base and augmentation; only the loss differs.
      B2b (no aug, CE)  ->  B3t_ce_aug      isolates the effect of augmentation
      B3t_ce_aug        ->  B3t_focal_aug / B3t_wce_aug / B3t_la_aug   isolate the loss
    Two seeds each (not one), because with 193 validation images a single
    seed can differ by more than the effect we are measuring.
    """
    base = base_for_b3()
    cands = b3_candidates(base)
    for cfg in cands:
        run(cfg, seeds)
    ids = [c["model_id"] for c in cands]
    winner, record = choose(ids, "B3 loss (all with augmentation)")
    freeze_recipe(winner, base)                    # writes configs/B3_final.yaml
    return summarise(ids), winner


def freeze_recipe(winner_id, base, path="configs/B3_final.yaml"):
    """Write the final recipe (Step 3, last tick box). The demo and
    the report read this file."""
    cand = next(c for c in b3_candidates(base) if c["model_id"] == winner_id)
    recipe = {k: v for k, v in cand.items() if k not in ("seed", "data_root", "num_workers", "notes")}
    recipe.update(model_id="B3", description="B3 final: " + cand["description"].replace(" [tuning]", ""))
    recipe["selected_from"] = winner_id
    recipe["seeds"] = [0, 1, 2, 3, 4]
    recipe["selection_rule"] = "see configs/model_selection_decisions.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    yaml.safe_dump(recipe, open(path, "w"), sort_keys=False)
    return recipe


def load_recipe(path="configs/B3_final.yaml"):
    r = yaml.safe_load(open(path))
    r.pop("selected_from", None); r.pop("seeds", None); r.pop("selection_rule", None)
    return r


def stage_b3_final(seeds=(0, 1, 2, 3, 4)):
    """Step 4: the frozen recipe, seeds 0-4. Only the seed changes."""
    if not os.path.exists("configs/B3_final.yaml"):
        raise RuntimeError("run stage_b3_tuning() and freeze_recipe() first")
    recipe = load_recipe()
    run(recipe, seeds)
    return summarise(["B3"])


def stage_vit(seed=0):
    """Step 5 (optional): DeiT-small with the B3 recipe, one seed."""
    recipe = load_recipe()
    recipe.update(model_id="B3_vit", model_name="deit_small_ft",
                  description="DeiT-small (timm) fine-tuned with the B3 recipe [extra comparison]")
    run(recipe, [seed])


# ------------------------------------------------------ Step 0 (check B0)

OFFICIAL_B0_SEED0 = {"val_acc": 0.793, "val_bal_acc": 0.448, "val_macro_f1": 0.503,
                     "val_ece": 0.093, "recall_mel": 0.571}      # from docs/baseline_notes.md section 3


def step0_compare(fresh_row, tol=0.011):
    """Compare a fresh B0 seed-0 row (dict) with the official row.

    The validation set has 193 images, so ONE image is 0.005 accuracy;
    tol = 0.011 allows about two images of GPU non-determinism. Larger
    differences mean something is wrong.
    """
    ok = True
    for k, v in OFFICIAL_B0_SEED0.items():
        d = abs(float(fresh_row[k]) - v)
        flag = "ok" if d <= tol else "TOO BIG"
        ok &= d <= tol
        print(f"{k:14s} official {v:.3f}  fresh {float(fresh_row[k]):.3f}  diff {d:.3f}  {flag}")
    print("STEP 0:", "PASSED, safe to build on" if ok else "FAILED, do not continue")
    return ok
