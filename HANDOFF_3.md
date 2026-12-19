# HANDOFF_3 — Person 3 → whole team

Status: **code, tests, rules and report text done; Kaggle run pending** (MC dropout + test set need the GPU and the
checkpoints). Fill the `\todo{}` marks in `report/sec6_to_9_person3.tex` from the files listed in section 4 after
the run.

## 1. Step 0 (check of the handover) — done locally, finish on Kaggle

| Check | Result |
|---|---|
| Every `results.csv` row recomputed from its saved `val_logits.npy` (32 runs, all metrics) | **32/32 match to 4 decimals** |
| Same 193 labels, same order, in every run | yes |
| Dropout p = 0.3 before the final Linear in every B2/B3/ViT config | yes |
| B3 seeds 0, 1 = B3t_ce_aug seeds 0, 1 | byte-identical logits: the tuning runs were reused as ensemble members (fine, but report it: these two seeds also chose the loss) |
| Checkpoints reproduce their saved logits | **run Part 1 of `notebooks/person3_kaggle.ipynb`** |

Things found in Person 2's package:
- HANDOFF_2 still says `<ADD LINK BEFORE SENDING>` for the checkpoint dataset, and B0/B1 checkpoints are not in git.
  The notebook restores missing B0/B1 checkpoints by retraining (accepted only if metrics match within 0.011);
  missing B2/B3 checkpoints stop the notebook.
- HANDOFF_2's DeiT numbers (acc 0.876, bal. acc 0.864, macro-F1 0.774) do not match `results.csv`
  (0.871 / 0.796 / 0.808, best epoch 4): the ViT was re-run after the handoff was written. Use `results.csv`.

## 2. What Person 3 added

| File | What |
|---|---|
| `configs/p3_rules.yaml` | every rule, written before any B4/B5/B6 number was computed |
| `reliability.py` | temperature scaling, ensemble, MSP/entropy/mutual information, conformal sets (LAC, APS), conformal malignancy threshold, decision layer, paired bootstrap, difficult-case subsets |
| `person3_val.py` | validation stage → `configs/final_system.yaml`, `configs/p3_decisions.json` |
| `person3_kaggle.py` | GPU parts: Step 0 on checkpoints, restore, B0_indep, fast MC dropout, one-time test run, error analysis, OOD |
| `final_analysis.py` | every test number/table/figure from saved test logits |
| `tests/test_person3.py` | maths tests + full fake-data pipeline (all pass) |
| `notebooks/person3_kaggle.ipynb` | run this on Kaggle, top to bottom |
| `report/sec4_approach_part2.tex`, `report/sec6_to_9_person3.tex`, `report/references_person3.bib` | report text |

## 3. Decisions (all in `configs/p3_rules.yaml`; reasons in report §4.2)

1. **B4**: one T per B3 seed on validation NLL. Found: B3 is over-confident (T = 1.23–1.94), the opposite of B0.
2. **B5**: ensemble (5×B3, average probabilities, then one T: "pool then calibrate") vs MC dropout (30 passes on
   each of the 5 seeds, same calibration). Winner by validation AURC (entropy), tie ≤ 0.005 → NLL → ensemble.
3. **Abstention score**: MSP vs entropy by AURC, tie → MSP. (Ensemble on validation: tied → MSP.)
4. **Decision order**: suspicious > defer > automatic benign answer.
5. **Malignancy threshold**: class-conditional conformal, k = ⌊(44+1)·0.1⌋ = 4th-lowest cancer score
   (expected recall ≥ 91% if val and test are exchangeable).
6. **Prediction sets**: LAC, α = 0.1 (APS reported only: it is very conservative here).
7. **Difficult cases**: Person 1's rule unchanged + an independent baseline (B0 seeds 3–4, `B0_indep`), because
   scoring B0 seeds 0–2 on a subset they define is circular.
8. **Bootstrap**: paired, 1,000 resamples, seed 0.

## 4. After the Kaggle run, these files hold the answers

| Question | File |
|---|---|
| Main test table (all models) | `results/final_test_results.csv`, `tables/p3_test_main.tex` |
| Is the gain real? | `results/p3_test/bootstrap.csv`, `tables/p3_bootstrap.tex` |
| What the decision layer does | `results/p3_test/system_test.json`, `tables/p3_coverage.tex` |
| Do the prediction sets cover 90%? | `results/p3_test/conformal_test.json` |
| Difficult cases | `results/p3_test/difficult_cases.json`, `tables/p3_per_class.tex`, `tables/p3_baseline_difficult.tex` |
| Error analysis | `results/p3_test/confident_errors.csv`, `border_attention.json`, figures `p3_*` |

## 5. What the demo needs

```python
import yaml, numpy as np, torch, models, gradcam, reliability as rl
cfg = yaml.safe_load(open("configs/final_system.yaml"))
members = []
for p in cfg["members"]:                                     # checkpoints/B3_seed0..4.pt
    m = models.build_model(cfg["model_name"], pretrained=False)
    m.load_state_dict(torch.load(p, map_location="cpu")); members.append(m.eval())
x, rgb = gradcam.preprocess("upload.png")                  # ImageNet normalisation, 224x224
with torch.no_grad():
    member_p = np.stack([m(x).softmax(1).numpy() for m in members])
probs = rl.scale_probs(member_p.mean(0), cfg["temperature"])          # (1, 7)
action = rl.decide(probs, cfg["tau_malignant"], cfg["tau_conf"], cfg["uncertainty_score"])[0]
pset = rl.lac_sets(probs, cfg["conformal_q_lac"])[0]                  # plausible diagnoses
heat = np.mean([gradcam.gradcam(m, "upload.png", target_class=int(probs.argmax()))["heatmap"] for m in members], 0)
print(rl.ACTION_NAMES[int(action)], dict(zip(cfg["classes"], probs[0].round(3))),
      [cfg["classes"][k] for k in np.where(pset)[0]])
```
If `cfg["method"] == "mc_dropout"`, use one member and `person3_kaggle.mc_dropout_probs` instead of the average.
Show "Educational use only, not a diagnosis" on the demo.

## 6. Open

- Run `notebooks/person3_kaggle.ipynb` (attach `medimeta-derm` + `p08-checkpoints`, GPU T4, Internet On).
- Add `B0_indep_seed3/4.pt` (and any restored B0/B1) to the `p08-checkpoints` Kaggle dataset (zip made in the last cell).
- Fill the `\todo{}` in the report, check names in the contribution statement, verify `references_person3.bib`.
- Merge §1–9 in Overleaf, unify figure numbering, add both new `.bib` files.
