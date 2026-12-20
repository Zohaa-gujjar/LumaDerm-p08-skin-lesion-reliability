# P08 – Reliable Recognition of Difficult Skin Lesions

CS320 Artificial Neural Networks & Deep Learning, Fall 2026, NUST SEECS.
Group: Abiha Khan, Moteba Rehman, Zohaa Mahmood.

Seven-class dermoscopic lesion classification on the MedIMeta `derm` dataset (HAM10000 images,
official ISIC 2018 splits: 10,015 train / 193 val / 1,512 test). The goal is **reliability**:
good performance on rare and malignant classes, honest confidence, and knowing when to defer,
not just high accuracy.

**Educational use only. Not for clinical diagnosis.**

## Project parts

| Part | Report | Notes |
|---|---|---|
| Data pipeline, leakage check, evaluation toolkit, baseline (B0), imbalance losses (B1) | §1–3 | `docs/baseline_notes.md` |
| Transfer learning (B2), final recipe (B3), DeiT comparison, Grad-CAM | §4.1, §5 | `docs/transfer_learning_notes.md` |
| Calibration (B4), ensemble vs MC dropout (B5), decision layer (B6), final test, error analysis | §4.2, §6–9 | `docs/reliability_notes.md` |

Who did what is in the report's contribution statement.

## Final results (test set, 1,512 images, used once)

| Model | Acc | Bal. acc | Macro-F1 | Rec. mel | ECE | AURC |
|---|---|---|---|---|---|---|
| B0 baseline CNN (3 seeds) | 0.663 | 0.353 | 0.360 | 0.452 | 0.031 | 0.133 |
| B3 fine-tuned ResNet-18 + augmentation (5 seeds) | 0.810 | 0.666 | 0.698 | 0.646 | 0.066 | 0.054 |
| DeiT-small (extra, 1 seed) | 0.829 | 0.678 | 0.722 | 0.649 | 0.102 | 0.045 |
| **Final system: 5× B3 ensemble + temperature** | **0.841** | **0.706** | **0.751** | **0.649** | 0.033 | **0.038** |

Decision layer: 288 of 307 cancers flagged (93.8%), 2 deferred, 17 wrongly cleared; 24.2% of benign lesions are
false alarms. All models: `results/final_test_results.csv`. Independent check: `python verify_test_results.py`.

## Baseline results (validation, mean ± std over seeds 0–2)

| Model | Acc | Bal. acc | Macro-F1 | ECE | Rec. mel | Rec. bcc | Rec. akiec |
|---|---|---|---|---|---|---|---|
| B0 baseline CNN (CE) | 0.810 ± 0.022 | 0.485 ± 0.037 | 0.524 ± 0.023 | 0.128 ± 0.031 | 0.635 ± 0.110 | 0.711 ± 0.192 | 0.292 ± 0.072 |
| B1 focal loss (chosen) | 0.814 ± 0.005 | 0.490 ± 0.011 | 0.526 ± 0.007 | 0.210 ± 0.025 | 0.587 ± 0.055 | 0.822 ± 0.102 | 0.250 ± 0.000 |
| B1 weighted CE | 0.606 ± 0.005 | 0.642 ± 0.061 | 0.444 ± 0.025 | 0.082 ± 0.012 | 0.540 ± 0.055 | 0.600 ± 0.200 | 0.500 ± 0.125 |

Full numbers: `results/results.csv` (one row per run). These are validation numbers.

## How to reproduce the reliability results

1. Locally (no GPU): `python tests/test_reliability_pipeline.py` (all tests) and `python calibration_and_decision.py --preview`.
2. Kaggle: run `notebooks/reliability_and_final_test.ipynb` top to bottom (GPU T4; inputs `medimeta-derm` and [`p08-final-checkpoints`](https://www.kaggle.com/datasets/abiha25/p08-final-checkpoints)).
   It checks every checkpoint (Step 0), trains B0_indep, runs MC dropout, freezes `configs/final_system.yaml`,
   commits it, then evaluates the test set once and builds every table and figure.
   The actual run, with all outputs, is `notebooks/reliability_and_final_test_executed.ipynb`.
3. All test numbers can be recomputed any time, without the GPU, by `final_analysis.run_all()` from `results/test/`.

## Repo layout

| Path | What it holds |
|---|---|
| `data.py` | official splits, loading, transforms, DataLoaders, data figures, leakage check |
| `models.py` | baseline CNN, pretrained ResNet-18 and DeiT-small |
| `train.py` | `run_experiment(config)`, losses, optimizers, schedules |
| `evaluate.py` | metrics, calibration, risk–coverage, plots, `log_result`, all from saved logits |
| `utils.py` | seeds, device, config saving, results.csv columns |
| `gradcam.py` | Grad-CAM heatmaps and the border-attention measure |
| `transfer_experiments.py` | every B2, B3 and DeiT training run, with the selection rules |
| `reliability.py` | calibration, uncertainty, conformal sets, decision layer, bootstrap |
| `calibration_and_decision.py` | validation stage: B4, B5, B6; writes `configs/final_system.yaml` |
| `gpu_evaluation.py` | checkpoint check, MC dropout, the one-time test run, Grad-CAM error analysis |
| `final_analysis.py` | every test number, table and figure from the saved test outputs |
| `verify_test_results.py` | independent re-computation of the headline results |
| `make_ablation_tables.py`, `make_report_assets.py` | LaTeX tables and figures for the report |
| `tests/` | tests for models, training, experiment logic and the reliability pipeline |
| `notebooks/` | `baseline_reproduction`, `rebuild_baseline_checkpoints`, `transfer_learning`, `reliability_and_final_test` (clean) and `..._executed` (the real run with outputs) |
| `configs/` | one JSON per run, `norm_stats.json`, `B3_final.yaml`, the decision logs, `p3_rules.yaml` (rules fixed in advance) and `final_system.yaml` (the frozen final system) |
| `checkpoints/` | `.pt` weights (small baseline ones in git; **all trained models** are in the Kaggle dataset [`abiha25/p08-final-checkpoints`](https://www.kaggle.com/datasets/abiha25/p08-final-checkpoints)) |
| `results/` | `results.csv`, one folder per run, `validation/`, `test/` (raw test outputs), `test_analysis/` |
| `figures/`, `tables/`, `report/` | figures, LaTeX tables and text of the report |
| `docs/` | detailed notes for each part |
| `classes.json` | fixed class order (0 mel, 1 nv, 2 bcc, 3 akiec, 4 bkl, 5 df, 6 vasc) |

**File names in older records.** The files were renamed by function after the final test. The executed notebook and older
commits use the old names: `person2_experiments.py` is now `transfer_experiments.py`, `person3_val.py` is
`calibration_and_decision.py`, `person3_kaggle.py` is `gpu_evaluation.py`, `results/p3_val` is `results/validation` and
`results/p3_test` is `results/test_analysis`. `configs/p3_rules.yaml` and `configs/final_system.yaml` are unchanged on purpose:
their SHA-256 fingerprints were recorded at the time of the test run.

## Project rules

1. The test set is not touched until the final evaluation (`get_loaders(include_test=False)` by default).
2. Every trained model saves its checkpoint, `val_logits.npy`, its config and one row in `results/results.csv`.
3. Seeds 0, 1, 2 (plus 3, 4 for the ensemble).
4. Class order is fixed in `classes.json`.
5. Never re-run experiments in your working copy just to check them (results.csv would get duplicate rows) — use the reproduction notebook.

## How to run (Kaggle)

**Setup (once):** Kaggle notebook with Accelerator **GPU T4 x1**, Internet **On**; Add Input → the
`medimeta-derm` dataset (MedIMeta `derm.zip` from Zenodo, DOI 10.5281/zenodo.7884735);
Add-ons → Secrets → `GITHUB_TOKEN` only if you need to push. Never put a token in a clone URL: it is saved in `.git/config`.

**Reproduce the baseline results (safe, never pushes):** import `notebooks/baseline_reproduction.ipynb`
into a new Kaggle notebook, set `GITHUB_USER` in the first cell, then Run All.
`MODE = "check"` rebuilds the data files, runs the toolkit self-test and trains B0 seed 0 (~10 min);
`MODE = "full"` trains all 9 B0/B1 runs (~40 min). It compares the new numbers with the official
`results.csv` at the end.

**Working on the project (your own working copy):**
```python
!git clone https://github.com/Zohaa-gujjar/LumaDerm-p08-skin-lesion-reliability.git
%cd LumaDerm-p08-skin-lesion-reliability
!pip install -q -r requirements.txt
import train
train.run_experiment({"model_id": "B0", "seed": 0, "description": "baseline CNN, plain CE"})
```

**Report:** the report is written on Overleaf, not in this repo. `python make_report_assets.py`
regenerates its tables and figures from our saved results into `overleaf_assets/` (ignored by git)
and zips them as `overleaf_report_assets.zip` for upload to the Overleaf project's `tables/` and
`figures/` folders.

## Reproducibility notes

- Software versions are pinned in `requirements.txt` (taken from the Kaggle image we used).
- Hardware: Kaggle, 1× NVIDIA T4. A B0/B1 run takes about 4 minutes.
- Seeds fix Python, NumPy, PyTorch, the DataLoader shuffling and the workers, and cuDNN runs in
  deterministic mode. Some GPU operations (and mixed precision) are still not bit-exact, so a
  re-run can differ from `results.csv` in about the third decimal.
