# P08 – Reliable Recognition of Difficult Skin Lesions

CS320 Artificial Neural Networks & Deep Learning, Fall 2026, NUST SEECS.
Group: Abiha Khan, Moteba Rehman, Zohaa Mahmood.

Seven-class dermoscopic lesion classification on the MedIMeta `derm` dataset (HAM10000 images,
official ISIC 2018 splits: 10,015 train / 193 val / 1,512 test). The goal is **reliability**:
good performance on rare and malignant classes, honest confidence, and knowing when to defer,
not just high accuracy.

**Educational use only. Not for clinical diagnosis.**

## Status

| Part | Owner | Status |
|---|---|---|
| Setup, data pipeline, leakage check, evaluation toolkit, B0, B1, report §1–3 | Person 1 (Zohaa) | done, see `HANDOFF_1.md` |
| Transfer learning B2a/B2b, B3 recipe ×5, DeiT, Grad-CAM, report §4.1, §5 | Person 2 (Moteba) | done, see `HANDOFF_2.md` |
| Step 0 check, calibration B4, ensemble vs MC dropout B5, decision layer B6 (conformal flag + prediction sets), final test, difficult-case + error analysis, report §4.2, §6–9 | Person 3 | done, see `HANDOFF_3.md` |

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

## Person 3: how to reproduce

1. Locally (no GPU): `python tests/test_person3.py` (all tests) and `python person3_val.py --preview`.
2. Kaggle: run `notebooks/person3_kaggle.ipynb` top to bottom (GPU T4; inputs `medimeta-derm` and `p08-checkpoints`).
   It checks every checkpoint (Step 0), trains B0_indep, runs MC dropout, freezes `configs/final_system.yaml`,
   commits it, then evaluates the test set once and builds every table and figure.
   The actual run, with all outputs, is `notebooks/person3_kaggle_executed.ipynb`.
3. All test numbers can be recomputed any time, without the GPU, by `final_analysis.run_all()` from `results/test/`.

## Repo layout

| Path | What it holds |
|---|---|
| `data.py` | official splits, in-memory loading, transforms, DataLoaders, data figures, leakage check |
| `models.py` | the baseline CNN (`build_model` for new models) |
| `train.py` | `run_experiment(config)`, losses (CE, weighted CE, focal) |
| `evaluate.py` | metrics, calibration, risk–coverage, plots, `log_result` — all from saved logits |
| `utils.py` | seeds, device, config saving, results.csv columns |
| `reliability.py` | Person 3: calibration, uncertainty, conformal sets, decision layer, bootstrap |
| `person3_val.py` / `person3_kaggle.py` / `final_analysis.py` | Person 3: validation stage, GPU stage + one-time test, test analysis |
| `configs/p3_rules.yaml`, `configs/final_system.yaml` | Person 3's pre-registered rules; the frozen final system (demo reads it) |
| `zohaa_assets.py` | builds the LaTeX tables + figures for the Overleaf report from saved results |
| `classes.json` | fixed class order (0 mel, 1 nv, 2 bcc, 3 akiec, 4 bkl, 5 df, 6 vasc) |
| `configs/` | `norm_stats.json` and one JSON config per run |
| `checkpoints/` | `.pt` weights (small baseline ones in git, big ones in a Kaggle dataset) |
| `results/` | `results.csv`, `class_counts.csv`, leakage files, one folder per run (`val_logits.npy`, `labels.npy`, `history.csv`, plots) |
| `figures/` | data figures used in the report |
| `notebooks/zohaa_person1.ipynb` | reproduces Person 1's work in a throwaway copy |

## Rules we all follow

1. The test set is not touched until Person 3's final step (`get_loaders(include_test=False)` by default).
2. Every trained model saves its checkpoint, `val_logits.npy`, its config and one row in `results/results.csv`.
3. Seeds 0, 1, 2 (plus 3, 4 for the ensemble).
4. Class order is fixed in `classes.json`.
5. Each handover ends with a `HANDOFF_X.md`.
6. Never re-run experiments in your working copy just to check them (results.csv would get duplicate rows) — use the reproduction notebook.

## How to run (Kaggle)

**Setup (once):** Kaggle notebook with Accelerator **GPU T4 x1**, Internet **On**; Add Input → the
`medimeta-derm` dataset (MedIMeta `derm.zip` from Zenodo, DOI 10.5281/zenodo.7884735);
Add-ons → Secrets → `GITHUB_TOKEN` (fine-grained token, this repo only) if the repo is private.

**Reproduce Person 1's results (safe, never pushes):** import `notebooks/zohaa_person1.ipynb`
into a new Kaggle notebook, set `GITHUB_USER` in the first cell, then Run All.
`MODE = "check"` rebuilds the data files, runs the toolkit self-test and trains B0 seed 0 (~10 min);
`MODE = "full"` trains all 9 B0/B1 runs (~40 min). It compares the new numbers with the official
`results.csv` at the end.

**Working on the project (your own working copy):**
```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone https://{token}@github.com/<owner>/p08-skin-lesion-reliability.git
%cd p08-skin-lesion-reliability
!pip install -q -r requirements.txt
import train
train.run_experiment({"model_id": "B0", "seed": 0, "description": "baseline CNN, plain CE"})
```

**Report:** the report is written on Overleaf, not in this repo. `python zohaa_assets.py`
regenerates its tables and figures from our saved results into `overleaf_assets/` (ignored by git)
and zips them as `zohaa_overleaf_assets.zip` for upload to the Overleaf project's `tables/` and
`figures/` folders.

## Reproducibility notes

- Software versions are pinned in `requirements.txt` (taken from the Kaggle image we used).
- Hardware: Kaggle, 1× NVIDIA T4. A B0/B1 run takes about 4 minutes.
- Seeds fix Python, NumPy, PyTorch, the DataLoader shuffling and the workers, and cuDNN runs in
  deterministic mode. Some GPU operations (and mixed precision) are still not bit-exact, so a
  re-run can differ from `results.csv` in about the third decimal.
