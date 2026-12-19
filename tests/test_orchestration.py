"""Tests for transfer_experiments.py and make_ablation_tables.py using a synthetic results.csv."""
import os, sys, json, tempfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))

def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name); assert cond, name

def row(mid, seed, f1, mel=.6, bcc=.7, akiec=.3, ece=.1):
    return dict(model_id=mid, description="x", seed=seed, val_acc=.8, val_bal_acc=.5, val_macro_f1=f1,
                val_ece=ece, recall_mel=mel, recall_bcc=bcc, recall_akiec=akiec, notes="")

with tempfile.TemporaryDirectory() as d:
    os.chdir(d); os.makedirs("results"); os.makedirs("configs"); os.makedirs("checkpoints")
    import transfer_experiments as transfer, make_ablation_tables as t
    rows = []
    for s in (0, 1, 2):
        rows += [row("B0", s, .52), row("B1_focal", s, .52), row("B2a", s, .60), row("B2b", s, .70 + .01 * s)]
    # tuning: la has best F1 by 0.004 only (inside tolerance) but wce has much higher malignant recall
    for s in (0, 1):
        rows += [row("B3t_ce_aug", s, .70), row("B3t_focal_aug", s, .71),
                 row("B3t_wce_aug", s, .712, mel=.9, bcc=.9, akiec=.6), row("B3t_la_aug", s, .716, mel=.6, bcc=.6, akiec=.3)]
    pd.DataFrame(rows).to_csv("results/results.csv", index=False)

    check("is_done false without checkpoint", not transfer.is_done("B2b", 0))
    open("checkpoints/B2b_seed0.pt", "w").close()
    check("is_done true with row + checkpoint", transfer.is_done("B2b", 0))

    winner, rec = transfer.choose(["B2a", "B2b"], "B3 starting point (B2a vs B2b)")
    check("B2b wins on macro-F1 (no tie)", winner == "B2b" and not rec["tie_rule_used"])
    base = transfer.base_for_b3()
    check("B3 starts from the B2b recipe", base["model_id"] == "B2b" and base["optimizer"] == "adamw")
    cands = transfer.b3_candidates(base)
    check("4 tuning candidates, augmentation on, distinct ids",
          len(cands) == 4 and all(c["augment"] for c in cands) and len({c["model_id"] for c in cands}) == 4)
    w, rec = transfer.choose([c["model_id"] for c in cands], "B3 loss (all with augmentation)")
    check("tie rule: candidates within 0.01 -> highest malignant recall wins (wce)", w == "B3t_wce_aug" and rec["tie_rule_used"])
    recipe = transfer.freeze_recipe(w, base)
    r2 = transfer.load_recipe()
    check("B3_final.yaml round-trips, model_id B3, loss weighted_ce, aug on, lr 1e-4/1e-3",
          r2["model_id"] == "B3" and r2["loss"] == "weighted_ce" and r2["augment"] is True
          and r2["lr_backbone"] == 1e-4 and r2["lr_head"] == 1e-3)
    transfer.choose(["B2a", "B2b"], "B3 starting point (B2a vs B2b)")
    check("decisions log replaces instead of duplicating", len(json.load(open(transfer.DECISIONS))) == 2)

    t.ablation_table(); t.tuning_table()
    check("ablation tex written with mean +- std", "$\\pm$" in open("tables/ablation_B0_B3.tex").read())
    check("tuning table lists every run (8)", len(pd.read_csv("tables/tuning_runs.csv")) == 8)
    ok = transfer.step0_compare({"val_acc": .795, "val_bal_acc": .45, "val_macro_f1": .503, "val_ece": .093, "recall_mel": .571})
    bad = transfer.step0_compare({"val_acc": .70, "val_bal_acc": .45, "val_macro_f1": .503, "val_ece": .093, "recall_mel": .571})
    check("step0: small diff passes, big diff fails", ok and not bad)
print("\nORCHESTRATION TESTS PASSED")
