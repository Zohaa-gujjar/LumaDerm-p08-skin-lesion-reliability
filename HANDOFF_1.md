# HANDOFF_1 — Person 1 → Person 2

From: Zohaa (Person 1) · Date: 29 Nov 2026

Everything below is on GitHub (`main`). Read this fully before you start; the "odd things" section matters for your choices.

## 1. What's done

| Item | Status | Where |
|---|---|---|
| Repo, folder structure, pinned `requirements.txt` | done | repo root |
| `set_seed`, seeded DataLoaders, `results.csv` columns | done | `utils.py` |
| Data pipeline (official MedIMeta splits, in-memory loading, transforms, augmentation flag, weighted-sampler flag) | done | `data.py` |
| Fixed class order | done | `classes.json` |
| Class counts + figures | done | `results/class_counts.csv`, `figures/class_distribution.png`, `figures/samples.png` |
| Leakage check (+ figure of closest pairs) | done | `results/leakage_check.json`, `results/leakage_pairs.csv`, `figures/leakage_pairs.png` |
| Evaluation toolkit, self-tested | done | `evaluate.py` |
| Baseline CNN | done | `models.py` |
| Training loop + losses (CE, weighted CE, focal) | done | `train.py` |
| B0 × 3 seeds, B1 focal × 3, B1 weighted CE × 3 | done | `checkpoints/`, `results/<run>/`, `configs/<run>.json`, `results/results.csv` |
| Report §1–3 + references | done | Overleaf project (link: ____) |
| Clean reproduction notebook | done | `notebooks/zohaa_person1.ipynb` |

## 2. Results (validation, mean ± std over seeds 0–2)

| Model | Acc | Bal. acc | Macro-F1 | ECE | Rec. mel | Rec. bcc | Rec. akiec |
|---|---|---|---|---|---|---|---|
| B0 (CE) | 0.810 ± 0.022 | 0.485 ± 0.037 | 0.524 ± 0.023 | 0.128 ± 0.031 | 0.635 ± 0.110 | 0.711 ± 0.192 | 0.292 ± 0.072 |
| **B1 focal (chosen)** | 0.814 ± 0.005 | 0.490 ± 0.011 | 0.526 ± 0.007 | 0.210 ± 0.025 | 0.587 ± 0.055 | 0.822 ± 0.102 | 0.250 ± 0.000 |
| B1 weighted CE | 0.606 ± 0.005 | 0.642 ± 0.061 | 0.444 ± 0.025 | 0.082 ± 0.012 | 0.540 ± 0.055 | 0.600 ± 0.200 | 0.500 ± 0.125 |

**B1 decision: focal loss** (γ = 2), chosen by our pre-agreed rule (higher mean val macro-F1).
Be aware: focal is **not** a real improvement over B0 (difference is inside seed noise), and it makes calibration worse. Weighted CE boosts rare-class recall but over-predicts rare classes (e.g. ~10 "df" predictions per run vs 1 true df). So when you add "Person 1's imbalance loss" to B3, please check on validation whether it actually helps the pretrained model, and record both.

## 3. Your Step 0 (check my numbers)

Re-run B0 seed 0 and compare with this row of `results/results.csv`:
`B0, seed 0: val_acc 0.793, val_bal_acc 0.448, val_macro_f1 0.503, val_ece 0.093, recall_mel 0.571`

Easiest way: open `notebooks/zohaa_person1.ipynb` in a **new** Kaggle notebook, set `GITHUB_USER`, Run All (MODE = "check"). It works in a throwaway copy and cannot push. Differences in the 3rd decimal are normal (GPU ops are not bit-exact); bigger ones mean something is wrong — tell me.

## 4. How to use my code for your models

```python
import train
train.run_experiment({"model_id": "B2a", "seed": 0, "model_name": "resnet18_frozen",
                      "norm": "imagenet", "description": "..."})
```

- **Add your models** in `models.build_model(name)`. Remember: keep `Dropout(p=0.3)` before the final Linear in every model from B2 on (Person 3 needs it for MC dropout).
- **ImageNet normalisation:** pass `"norm": "imagenet"`.
- **Augmentation / balanced sampler:** `"augment": True`, `"weighted_sampler": True`.
- **Losses:** `"loss": "ce" | "weighted_ce" | "focal"`, `"focal_gamma": 2.0`.
- **What you need to add to `train.py`:** it only has Adam with one learning rate and no schedule. For B2b/B3 you need AdamW with two learning rates (backbone 1e-4, head 1e-3), weight decay and a cosine/step schedule. Change the optimizer lines in `run_experiment` (add config keys, keep the defaults so B0/B1 still reproduce). Early stopping on val macro-F1 can reuse the "best so far" logic that's already there.
- Every run automatically saves checkpoint, `val_logits.npy` + `labels.npy`, config, history, learning curves, confusion matrix, reliability diagram and one `results.csv` row.
- **Metrics/plots** on saved logits: `evaluate.compute_metrics(logits, labels)`, `evaluate.print_metrics(...)`, `evaluate.plot_risk_coverage({...})`, `evaluate.summarise_results()`.
- **Report tables:** `zohaa_assets.make_ladder_table([...model ids...], path, caption, label)` makes a LaTeX mean ± std table straight from logits. Upload the `.tex` it writes to the Overleaf `tables/` folder and `\input{tables/...}` it.

## 5. Odd things / things to know

1. **Data path.** `data.DERM_PATH` points to the Kaggle dataset `zohaamahmood/medimeta-derm`. Add that dataset to your notebook (I share it with you on Kaggle); if your path differs, set `data.DERM_PATH` and `train.DEFAULT_CONFIG["data_root"]`.
2. **Tiny validation set:** 193 images, only **1 df, 3 vasc, 8 akiec**. df recall on val is always 0 or 1. Use 3 seeds and don't over-read differences of a few points. Person 3: thresholds/temperature rest on few rare examples — say so in the report.
3. **The baseline is *under*-confident**, not over-confident (mean confidence 0.67–0.74 vs accuracy 0.79–0.83). Focal makes this worse. Expect temperature scaling to give T < 1 for these models.
4. **B0 underfits** (best epoch 19/20 for seed 0, train loss still falling). That's the brief's fixed protocol; we kept it and wrote it in §3.
5. **Leakage:** no shared file names, no exact or near pixel copies across splits. But MedIMeta has no lesion IDs, so different photos of the same lesion can't be ruled out (a few close-looking pairs in `figures/leakage_pairs.png`). Person 3 should repeat this in Limitations.
6. **Test set is locked:** `get_loaders(..., include_test=False)` is the default. Only Person 3's final script sets it to True.
7. **Checkpoints in git:** the small B0/B1 `.pt` files are committed (`git add -f`). Your ResNet checkpoints (~45 MB each) should **not** go in git: put them in a Kaggle dataset (e.g. `p08-checkpoints`) and write the link in HANDOFF_2.
8. **results.csv appends.** Never re-run experiments inside your working copy just to "check" — you'll get duplicate rows. Use the reproduction notebook (throwaway copy) for checks.
9. **Difficult-case rule (for Person 3), fixed in report §1.6:** an image is baseline-difficult if B0 (softmax averaged over seeds 0–2) misclassifies it or gives the true class a margin < 0.2 over the next class. Please don't change it.

## 6. Not done / open

- Overleaf `references.bib`: the author list of `young2021stress` needs copying exactly from the DOI page.
- Course code: proposal says CS-423, brief says CS320. The report uses CS320 — confirm with the instructor.
