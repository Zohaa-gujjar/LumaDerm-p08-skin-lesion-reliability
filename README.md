# P08 – Reliable Recognition of Difficult Skin Lesions

CS320 Artificial Neural Networks & Deep Learning, Fall 2026, NUST SEECS.
Group: Abiha Khan, Moteba Rehman, Zohaa Mahmood.

Seven-class dermoscopic lesion classification on the MedIMeta `derm` dataset
(HAM10000 images), where the goal is reliability (rare/malignant classes,
calibration, and knowing when to defer), not just accuracy.

**Educational use only. Not for clinical diagnosis.**

## Repo layout

| Path | What it holds |
|---|---|
| `data.py` | loading the official splits, transforms, DataLoaders |
| `models.py` | the baseline CNN (and later models) |
| `train.py` | training loop, losses, saving checkpoints + logits |
| `evaluate.py` | metrics, calibration, plots, risk–coverage, `log_result` |
| `utils.py` | seeds, device, config saving, results.csv setup |
| `configs/` | one config file per run |
| `checkpoints/` | `.pt` files (kept in Kaggle, ignored by git) |
| `results/` | `results.csv`, saved `val_logits.npy` per run |
| `figures/` | every plot used in the report |
| `notebooks/` | Kaggle notebooks we run |

## Rules we all follow

1. The test set is not touched until Person 3's final step.
2. Every trained model saves its checkpoint, `val_logits.npy`, its config and one row in `results/results.csv`.
3. Seeds 0, 1, 2 (plus 3, 4 for the ensemble).
4. Class order is fixed in `classes.json`.
5. Each handover ends with a `HANDOFF_X.md`.

## How to run (Kaggle)

1. Create a Kaggle notebook. Settings → Accelerator: **GPU T4 x1**, Internet: **On**.
2. Add Input → Datasets → add our `medimeta-derm` dataset (the unzipped `derm` folder).
3. Add our GitHub token as a Kaggle secret called `GITHUB_TOKEN` (Add-ons → Secrets).
4. First cell:

```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone https://{token}@github.com/<owner>/p08-skin-lesion-reliability.git
%cd p08-skin-lesion-reliability
!pip install -q -r requirements.txt
```

5. Run the notebook cells in `notebooks/` in order.

(More detail gets added as each part is finished.)
