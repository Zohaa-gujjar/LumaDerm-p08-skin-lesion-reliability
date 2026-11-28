"""
utils.py
Small helpers that every other file uses: seeding, device, saving configs,
and setting up results/results.csv.

Written by Zohaa (Person 1). Please don't change RESULTS_COLUMNS or the seed
logic without telling the group, because all our numbers depend on them.
"""

import os
import json
import random

import numpy as np
import torch


# Columns of results/results.csv. These come straight from our work division,
# so every model (B0 ... B6) logs the same things in the same order.
RESULTS_COLUMNS = [
    "model_id", "description", "seed",
    "val_acc", "val_bal_acc", "val_macro_f1",
    "val_ece", "val_nll", "val_brier",
    "recall_mel", "recall_bcc", "recall_akiec",
    "notes",
]

# Seeds we agreed on. 0,1,2 for normal runs, 3,4 only for Person 2's ensemble.
SEEDS = [0, 1, 2]
ENSEMBLE_SEEDS = [0, 1, 2, 3, 4]


def set_seed(seed):
    """Fix every source of randomness I know of so a run can be repeated.

    Python's random, NumPy and PyTorch (CPU + all GPUs) each have their own
    random generator, so all of them need the same seed. The cudnn flags make
    the GPU pick deterministic conv algorithms (a bit slower but repeatable).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Passed to DataLoader(worker_init_fn=...).

    Each DataLoader worker is a separate process with its own NumPy/random
    state. Without this, random augmentations inside workers would not follow
    our seed. torch.initial_seed() is already different per worker, so I
    derive the other two seeds from it.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed):
    """A torch.Generator for the DataLoader, so shuffling order is fixed too."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_device():
    """Use the GPU if Kaggle gave us one, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save_config(config, path):
    """Save the settings of a run (lr, epochs, loss, seed...) next to its outputs.

    I use JSON instead of YAML so we don't need an extra package.
    """
    save_json(config, path)


def init_results_csv(path="results/results.csv"):
    """Create results.csv with only the header row, if it doesn't exist yet.

    It never overwrites an existing file, so old rows are safe.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(",".join(RESULTS_COLUMNS) + "\n")
    return path
