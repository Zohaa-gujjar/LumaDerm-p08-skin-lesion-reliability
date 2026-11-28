"""
data.py
Everything about the data: reading the official MedIMeta splits, the fixed
class order (classes.json), transforms, DataLoaders, the two data figures and
the leakage check.

Written by Zohaa (Person 1).

How the MedIMeta "derm" folder looks (I checked it on Kaggle):
    derm/
      info.yaml              -> task names, class names, split sizes
      annotations.csv        -> one row per image (filepath, split, original ISIC file name...)
      images.hdf5            -> all 11,720 images in one array
      splits/train.txt ...   -> which images belong to which split
      task_labels/disease category.npy -> the label of every image

Why I don't read images one by one from disk: the whole image array is only
about 1.8 GB (11720 x 224 x 224 x 3 bytes), so I load it into RAM once. After
that every batch comes from memory, which makes training a lot faster on
Kaggle and avoids sharing an open HDF5 file between DataLoader workers.
I still use MedIMeta's own split files and label file, so the splits are the
official ones.
"""

import os
import hashlib

import h5py
import numpy as np
import pandas as pd
import yaml
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from utils import save_json, load_json, seed_worker, make_generator


# ---------------------------------------------------------------- constants

DERM_PATH = "/kaggle/input/datasets/zohaamahmood/medimeta-derm/derm"
TASK_NAME = "disease category"

# short names in the SAME order as info.yaml (index 0 = melanoma, etc.)
SHORT_NAMES = ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]

# melanoma, basal cell carcinoma, actinic keratosis / Bowen's -> the dangerous ones
MALIGNANT = [0, 2, 3]

# ImageNet statistics, Person 2 needs these for the pretrained ResNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------- class order file

def build_classes_json(root=DERM_PATH, out_path="classes.json"):
    """Read the class names from info.yaml and save the fixed class order.

    Every script after this reads classes.json instead of guessing the order.
    """
    info = yaml.safe_load(open(os.path.join(root, "info.yaml")))
    task = next(t for t in info["tasks"] if t["task_name"] == TASK_NAME)
    labels = task["labels"]                     # dict like {0: 'Melanoma', 1: ...}
    classes = []
    for idx in sorted(labels.keys()):
        classes.append({"index": int(idx),
                        "short": SHORT_NAMES[int(idx)],
                        "name": labels[idx],
                        "malignant": int(idx) in MALIGNANT})
    save_json(classes, out_path)
    return classes


def load_classes(path="classes.json"):
    return load_json(path)


# ------------------------------------------------------------ reading splits

def read_split_indices(root, split):
    """Image indices of one split, from MedIMeta's splits/<split>.txt.

    Each line looks like 'images/000123.tiff', so the index is the number.
    (This is exactly how the medimeta package does it internally.)
    """
    with open(os.path.join(root, "splits", f"{split}.txt")) as f:
        paths = [line.strip() for line in f if line.strip()]
    return np.array(sorted(int(p.split("/")[-1].split(".")[0]) for p in paths))


def read_all_labels(root):
    return np.load(os.path.join(root, "task_labels", f"{TASK_NAME}.npy")).astype(np.int64)


_IMAGE_CACHE = {}

def load_all_images(root):
    """Load images.hdf5 into one uint8 array of shape (N, 224, 224, 3).

    Cached, so calling it twice in the same notebook doesn't read the disk again.
    """
    if root in _IMAGE_CACHE:
        return _IMAGE_CACHE[root]
    with h5py.File(os.path.join(root, "images.hdf5"), "r") as f:
        images = f["images"][:]
    # the paper says N x C x H x W, the loader code treats it as N x H x W x C,
    # so I handle both and always end up with channels last
    if images.ndim == 4 and images.shape[1] == 3 and images.shape[-1] != 3:
        images = images.transpose(0, 2, 3, 1)
    images = np.ascontiguousarray(images)
    _IMAGE_CACHE[root] = images
    return images


def load_split(root, split):
    """Returns (images, labels) of one split, both as numpy arrays."""
    idx = read_split_indices(root, split)
    images = load_all_images(root)[idx]
    labels = read_all_labels(root)[idx]
    return images, labels


def class_counts(labels, num_classes=7):
    return np.bincount(labels, minlength=num_classes)


# -------------------------------------------------------------- transforms

def compute_norm_stats(train_images, out_path="configs/norm_stats.json"):
    """Per-channel mean/std of the TRAINING images only (never val/test).

    Used to normalise the baseline CNN, since it is trained from scratch and
    ImageNet statistics have nothing to do with it.
    """
    x = train_images.astype(np.float32) / 255.0
    mean = x.mean(axis=(0, 1, 2)).tolist()
    std = x.std(axis=(0, 1, 2)).tolist()
    stats = {"mean": mean, "std": std}
    save_json(stats, out_path)
    return stats


def get_transforms(train, augment=False, norm="dataset",
                   stats_path="configs/norm_stats.json"):
    """Build the transform pipeline.

    train=True + augment=True -> random flips, rotation, colour jitter and
    random resized crop. Everything else (val/test, or train with augment off)
    -> just resize + normalise, so the model sees the image unchanged.

    norm: "dataset" (our own train mean/std, for the baseline)
          "imagenet" (for pretrained models later)
    """
    if norm == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        stats = load_json(stats_path)
        mean, std = stats["mean"], stats["std"]

    steps = [transforms.Resize((224, 224))]   # images are already 224, kept for safety
    if train and augment:
        steps += [
            # a lesion has no "up" or "left" in dermoscopy, so both flips are fine
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            # kept mild, because colour is actually a diagnostic clue in skin lesions
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


# ------------------------------------------------------------------ dataset

class DermDataset(Dataset):
    """Images already in memory as uint8, labels as ints."""

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = Image.fromarray(self.images[i])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])


def make_weighted_sampler(labels, seed):
    """Sampler that picks every class equally often on average.

    Each image gets weight 1 / (number of images of its class), so a rare
    dermatofibroma image is drawn much more often than a nevus image.
    Only for training, and only if Person 2 switches it on.
    """
    counts = class_counts(labels)
    sample_weights = 1.0 / counts[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
        generator=make_generator(seed),
    )


def get_loaders(root=DERM_PATH, batch_size=64, seed=0, augment=False,
                weighted_sampler=False, norm="dataset", num_workers=2,
                include_test=False):
    """Build the train and val DataLoaders (and test only if asked).

    include_test is False by default on purpose: our rule is that nobody
    touches the test set until Person 3's final evaluation, so it has to be
    switched on deliberately.

    Shuffle is on for train only. Val/test keep a fixed order so saved logits
    line up with the labels every time.
    """
    loaders = {}
    tr_x, tr_y = load_split(root, "train")
    train_ds = DermDataset(tr_x, tr_y, get_transforms(True, augment, norm))
    if weighted_sampler:
        loaders["train"] = DataLoader(
            train_ds, batch_size=batch_size,
            sampler=make_weighted_sampler(tr_y, seed),
            num_workers=num_workers, worker_init_fn=seed_worker,
            pin_memory=True)
    else:
        loaders["train"] = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            generator=make_generator(seed),
            num_workers=num_workers, worker_init_fn=seed_worker,
            pin_memory=True)

    splits = ["val"] + (["test"] if include_test else [])
    for split in splits:
        x, y = load_split(root, split)
        ds = DermDataset(x, y, get_transforms(False, False, norm))
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, pin_memory=True)
    return loaders


# ------------------------------------------------------------------ figures

def plot_class_distribution(root=DERM_PATH, out_path="figures/class_distribution.png",
                            csv_path="results/class_counts.csv"):
    """Table + bar chart of how many images each class has in each split.

    The test split is only COUNTED here (labels, no images, no model), which
    is allowed. It is needed for the dataset table in the report.
    """
    import matplotlib.pyplot as plt

    labels = read_all_labels(root)
    table = {}
    for split in ["train", "val", "test"]:
        table[split] = class_counts(labels[read_split_indices(root, split)])
    df = pd.DataFrame(table, index=SHORT_NAMES)
    df["train_%"] = (100 * df["train"] / df["train"].sum()).round(1)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(SHORT_NAMES))
    w = 0.27
    for k, split in enumerate(["train", "val", "test"]):
        bars = ax.bar(x + (k - 1) * w, df[split], w, label=split)
        ax.bar_label(bars, fontsize=7, padding=1)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_NAMES)
    ax.set_yscale("log")    # log scale, otherwise nevus hides every other class
    ax.set_ylabel("number of images (log scale)")
    ax.set_title("Images per class in each split (MedIMeta derm)")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return df


def plot_samples(root=DERM_PATH, per_class=5, seed=0, out_path="figures/samples.png"):
    """Grid of random training images, one row per class."""
    import matplotlib.pyplot as plt

    images, labels = load_split(root, "train")
    rng = np.random.default_rng(seed)
    classes = load_classes() if os.path.exists("classes.json") else None
    fig, axes = plt.subplots(7, per_class, figsize=(per_class * 1.6, 7 * 1.7))
    for c in range(7):
        idx = rng.choice(np.where(labels == c)[0], per_class, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(images[i])
            ax.axis("off")
        name = classes[c]["short"] if classes else SHORT_NAMES[c]
        axes[c, 0].set_title(name, loc="left", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------- leakage check

def _dhash(img, size=8):
    """Difference hash: shrink to 9x8 grey, compare neighbouring pixels.

    Gives a 64-bit fingerprint that stays almost the same for near-identical
    copies (re-saved, slightly resized), unlike an exact byte hash.
    """
    g = Image.fromarray(img).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits).view(">u8")[0]


def _hamming_min(query_hashes, ref_hashes):
    """For each query hash, the smallest number of differing bits to any ref hash."""
    ref = ref_hashes.astype(np.uint64)
    out = np.empty(len(query_hashes), dtype=np.int64)
    for k, q in enumerate(query_hashes.astype(np.uint64)):
        x = np.bitwise_xor(ref, q)
        out[k] = np.unpackbits(x.view(np.uint8)).reshape(len(ref), 64).sum(1).min()
    return out


def leakage_check(root=DERM_PATH, near_dup_bits=4, out_path="results/leakage_check.json"):
    """Check whether the same image appears in more than one split.

    MedIMeta has no lesion IDs, so I do three checks instead:
      1. original ISIC file names shared between splits
      2. exact pixel copies shared between splits (MD5 of the pixels)
      3. near-copies: perceptual hash within `near_dup_bits` bits

    Honest limitation: two different photos of the same lesion (different
    zoom or angle) will usually NOT be caught by any of these.
    """
    ann = pd.read_csv(os.path.join(root, "annotations.csv"))
    images = load_all_images(root)
    idx = {s: read_split_indices(root, s) for s in ["train", "val", "test"]}

    # file names are "images/000123.tiff", same numbering as the split files
    ann["index"] = ann["filepath"].str.extract(r"(\d+)").astype(int)
    ann = ann.set_index("index")
    names = {s: set(ann.loc[idx[s], "original_filepath"].map(os.path.basename))
             for s in idx}

    md5 = {s: [hashlib.md5(images[i].tobytes()).hexdigest() for i in idx[s]] for s in idx}
    dh = {s: np.array([_dhash(images[i]) for i in idx[s]]) for s in idx}

    report = {"near_dup_threshold_bits": near_dup_bits}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        dmin = _hamming_min(dh[b], dh[a])
        report[f"{a}-{b}"] = {
            "shared_file_names": len(names[a] & names[b]),
            "exact_pixel_copies": len(set(md5[a]) & set(md5[b])),
            f"near_copies_in_{b}": int((dmin <= near_dup_bits).sum()),
        }
    # copies inside train are not leakage, but good to know for the report
    report["exact_copies_within_train"] = len(md5["train"]) - len(set(md5["train"]))
    save_json(report, out_path)
    return report
