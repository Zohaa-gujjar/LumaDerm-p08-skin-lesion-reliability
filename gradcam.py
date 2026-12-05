"""
gradcam.py
Grad-CAM heatmaps for the pretrained models.  Written by Moteba (Person 2).

Main entry points
    gradcam(model, image)                 -> heatmap + prediction for ONE image
    plot_gradcam_examples(model, ...)     -> figures/gradcam_examples.png
    border_attention(heatmap)             -> how much attention sits in the dark
                                             corners / image border (shortcut check)

How Grad-CAM works (Selvaraju et al., 2017), in 4 lines:
  1. Run the image forward and keep the feature maps A of the last conv block
     (layer4 of ResNet-18: 512 maps of 7x7).
  2. Take the score of the class we care about and back-propagate it to A.
  3. Average each map's gradient over its 7x7 positions -> one weight per map
     (how much that map pushes the class score up).
  4. Heatmap = ReLU( sum_k weight_k * A_k ), scaled to 0..1 and stretched to
     224x224. Only positive evidence is kept.
`method="gradcam++"` uses the Grad-CAM++ weighting (Chattopadhyay et al.,
2018), which separates several small spots better. Useful when a lesion is
small or there are several spots.

The image can be a file path, a PIL image, a numpy array (H,W,3 uint8) or an
already-normalised tensor (3,H,W) / (1,3,H,W): the demo can pass an uploaded
file straight in.

Not a diagnosis tool: a heatmap shows where the network looked, not that the
network is right.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import IMAGENET_MEAN, IMAGENET_STD, SHORT_NAMES


# ------------------------------------------------------------ preprocessing

def preprocess(image, norm="imagenet", size=224):
    """Turn any supported image input into a (1,3,224,224) float tensor and a
    224x224x3 uint8 picture (for drawing). Uses the same normalisation as the
    validation pipeline in data.get_transforms."""
    if isinstance(image, torch.Tensor):
        x = image.float()
        if x.ndim == 3:
            x = x.unsqueeze(0)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        rgb = (x * std + mean).clamp(0, 1)[0].permute(1, 2, 0).numpy()   # undo normalisation
        return x, (rgb * 255).astype(np.uint8)
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGB").resize((size, size), Image.BILINEAR)
    rgb = np.asarray(image, dtype=np.uint8)
    arr = rgb.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    x = torch.from_numpy(((arr - mean) / std).transpose(2, 0, 1)).unsqueeze(0)
    return x, rgb


# ------------------------------------------------------------------ Grad-CAM

def _find_layer(model, layer):
    if layer is not None:
        return layer
    target = getattr(model, "target_layer", None)
    if target is None:
        raise ValueError("model has no .target_layer; pass layer=... explicitly")
    return target


def gradcam(model, image, target_class=None, layer=None, method="gradcam",
            norm="imagenet", device=None):
    """Heatmap for one image.

    target_class: class index to explain. None = the predicted class. Pass the
                  true class to see "what would make it say melanoma?".
    Returns a dict:
        heatmap  (224,224) float in 0..1
        rgb      (224,224,3) uint8, the image as the model saw it
        pred     predicted class index
        probs    (7,) softmax probabilities
        target   the class that was explained
    The model is put in eval mode and restored afterwards.
    """
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    layer = _find_layer(model, layer)
    x, rgb = preprocess(image, norm)
    # a frozen model has no parameter needing gradients, so make the INPUT require
    # one: that keeps the whole path to the target layer in the autograd graph
    x = x.to(device).requires_grad_(True)

    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            probs = logits.softmax(1)[0].detach().cpu().numpy()
            pred = int(logits.argmax(1))
            target = pred if target_class is None else int(target_class)
            model.zero_grad(set_to_none=True)
            logits[0, target].backward()
    finally:
        handle.remove()
        model.train(was_training)

    act, grad = store["act"], store["grad"]
    if act.ndim == 3:                      # ViT tokens (1, tokens, dim) -> (1, dim, h, w)
        act, grad = _tokens_to_map(act), _tokens_to_map(grad)
    act, grad = act.detach(), grad.detach()
    if method == "gradcam":
        weights = grad.mean(dim=(2, 3), keepdim=True)
    elif method == "gradcam++":
        g2, g3 = grad ** 2, grad ** 3
        denom = 2 * g2 + act.sum(dim=(2, 3), keepdim=True) * g3
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
    else:
        raise ValueError(f"unknown method: {method}")
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = (cam / cam.max()).cpu().numpy() if cam.max() > 0 else cam.cpu().numpy()
    return {"heatmap": cam, "rgb": rgb, "pred": pred, "probs": probs, "target": target}


def _tokens_to_map(t):
    """(1, 1+N, D) ViT tokens -> (1, D, h, w), dropping the CLS token."""
    t = t[:, 1:, :]
    n = int(round(t.shape[1] ** 0.5))
    return t.transpose(1, 2).reshape(1, -1, n, n)


def overlay(rgb, heatmap, alpha=0.45):
    """Blend a heatmap (jet colours) onto the image. Returns uint8 (H,W,3)."""
    import matplotlib
    colours = matplotlib.colormaps["jet"](heatmap)[..., :3]
    out = (1 - alpha) * (rgb / 255.0) + alpha * colours
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------ shortcut / artefact check

def border_attention(heatmap, radius=0.5):
    """Share of the heatmap's energy that lies OUTSIDE the central disc.

    Dermoscopy images are round-ish with dark vignette corners, and often
    contain rulers or ink marks near the edge. A lesion is normally near the
    centre. If most attention sits outside a disc of `radius` (as a fraction
    of the half-width), the model may be using a shortcut. Compare with the
    value of a perfectly uniform heatmap, uniform_border_share(radius)
    (0.80 for radius 0.5): clearly ABOVE it means attention on the border.
    Returns a number in 0..1.  [Used by Person 3 in the error analysis.]
    """
    h, w = heatmap.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((yy - (h - 1) / 2) / (h / 2)) ** 2 + ((xx - (w - 1) / 2) / (w / 2)) ** 2)
    total = heatmap.sum()
    return float(heatmap[r > radius].sum() / total) if total > 0 else 0.0


def uniform_border_share(radius=0.5):
    """border_attention() of a heatmap that is the same everywhere: the
    reference value to compare against. = 1 - pi * radius^2 / 4."""
    return float(1 - np.pi * radius ** 2 / 4)


# --------------------------------------------------------------- the figure

def pick_examples(logits, labels, n_correct=3, n_wrong=3, seed=0):
    """Choose validation images for the figure: confident-correct ones from
    different classes first, then the most CONFIDENT mistakes (the most
    worrying kind)."""
    probs = torch.from_numpy(logits).softmax(1).numpy()
    pred, conf = probs.argmax(1), probs.max(1)
    right = np.where(pred == labels)[0]
    wrong = np.where(pred != labels)[0]
    chosen_right, seen = [], set()
    for i in right[np.argsort(-conf[right])]:       # most confident first, one per class
        if labels[i] not in seen:
            chosen_right.append(int(i)); seen.add(labels[i])
        if len(chosen_right) == n_correct:
            break
    chosen_wrong = [int(i) for i in wrong[np.argsort(-conf[wrong])][:n_wrong]]
    return chosen_right, chosen_wrong


def plot_gradcam_examples(model, images, labels, logits, out_path="figures/gradcam_examples.png",
                          n_correct=3, n_wrong=3, method="gradcam", classes=None,
                          norm="imagenet", device=None):
    """Figure with correct and wrong validation images and their heatmaps.

    images: uint8 array (N,224,224,3) of the VALIDATION split, in the same
            order as `logits` / `labels` (e.g. from data.load_split(root,"val")
            and results/<run>/val_logits.npy).
    Row 1: image, row 2: heatmap overlay. Title shows true -> predicted class
    with confidence, and the border-attention share.
    """
    import os
    import matplotlib.pyplot as plt

    names = classes or SHORT_NAMES
    right, wrong = pick_examples(logits, labels, n_correct, n_wrong)
    idx = right + wrong
    kinds = ["correct"] * len(right) + ["WRONG"] * len(wrong)
    fig, axes = plt.subplots(2, len(idx), figsize=(2.3 * len(idx), 5.0))
    axes = np.atleast_2d(axes).reshape(2, -1)
    for col, (i, kind) in enumerate(zip(idx, kinds)):
        res = gradcam(model, images[i], method=method, norm=norm, device=device)
        axes[0, col].imshow(res["rgb"])
        axes[1, col].imshow(overlay(res["rgb"], res["heatmap"]))
        axes[0, col].set_title(
            f"{kind}\ntrue {names[labels[i]]} -> {names[res['pred']]} "
            f"({res['probs'][res['pred']]:.2f})", fontsize=7)
        axes[1, col].set_title(f"border share {border_attention(res['heatmap']):.2f}", fontsize=7)
        axes[0, col].axis("off"); axes[1, col].axis("off")
    fig.suptitle(f"{method}: image (top) and attention (bottom), validation set", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return idx
