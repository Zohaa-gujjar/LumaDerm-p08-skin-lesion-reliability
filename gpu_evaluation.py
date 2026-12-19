"""
gpu_evaluation.py
The GPU parts of the reliability work. Run from notebooks/reliability_and_final_test.ipynb.

    import gpu_evaluation as gpu
    root = gpu.find_data_root();  gpu.collect_checkpoints()
    gpu.step0_checkpoints(root)          # Step 0: every checkpoint reproduces its saved val logits
    gpu.restore_checkpoint("B0_seed0", root)   # only if a checkpoint is missing
    gpu.train_b0_indep(root)             # B0 seeds 3, 4: independent baseline (difficult-case analysis)
    gpu.stage_mcd_val(root)              # MC dropout on validation -> then run calibration_and_decision.py
    gpu.final_test(root)                 # ONCE: test logits of every model (after final_system.yaml is committed)
    gpu.error_analysis(root)             # Grad-CAM of confident errors, deferred images, border attention
    gpu.ood_check(ood_root)              # stretch: clinical photos, does uncertainty go up?

Nothing here makes a choice: all choices are made on validation by
calibration_and_decision.py using configs/p3_rules.yaml.
"""

import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import data
import evaluate as ev
import models
import reliability as rl
import train

SEEDS5 = [0, 1, 2, 3, 4]
TEST_DIR = "results/test"
DONE = os.path.join(TEST_DIR, "DONE.json")
FINAL = "configs/final_system.yaml"
MCD_PASSES, MCD_SEED = 30, 0
NUM_WORKERS = int(os.environ.get("EVAL_NUM_WORKERS", 2))

# every model that gets a test row (run name = <model_id>_seed<seed>)
TEST_RUNS = ([f"B0_seed{s}" for s in (0, 1, 2)] + [f"B0_indep_seed{s}" for s in (3, 4)] +
             [f"B1_focal_seed{s}" for s in (0, 1, 2)] + [f"B1_wce_seed{s}" for s in (0, 1, 2)] +
             [f"B2a_seed{s}" for s in (0, 1, 2)] + [f"B2a_mlp_seed{s}" for s in (0, 1, 2)] +
             [f"B2b_seed{s}" for s in (0, 1, 2)] + [f"B3_seed{s}" for s in SEEDS5] + ["B3_vit_seed0"])
VAL_CHECK_RUNS = [r for r in TEST_RUNS if not r.startswith("B0_indep")]


# ------------------------------------------------------------------ setup

def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_data_root(base="/kaggle/input"):
    found = [d for d, _, f in os.walk(base) if "info.yaml" in f and os.path.basename(d) == "derm"]
    assert found, "add the medimeta-derm dataset (Add Input)"
    data.DERM_PATH = found[0]
    train.DEFAULT_CONFIG["data_root"] = found[0]
    return found[0]


def collect_checkpoints(base="/kaggle/input"):
    """Copy every *.pt from the attached Kaggle datasets into checkpoints/
    (never overwrites one that is already there). Returns the list found."""
    os.makedirs("checkpoints", exist_ok=True)
    got = []
    for p in glob.glob(os.path.join(base, "**", "*.pt"), recursive=True):
        dst = os.path.join("checkpoints", os.path.basename(p))
        if not os.path.exists(dst):
            shutil.copy(p, dst)
        got.append(os.path.basename(p))
    print(f"{len(got)} checkpoint files found in {base}")
    return sorted(got)


def run_config(run):
    return json.load(open(os.path.join("configs", f"{run}.json")))


def load_model(run, dev=None):
    cfg = run_config(run)
    m = models.build_model(cfg["model_name"], pretrained=False)      # weights come from the checkpoint
    m.load_state_dict(torch.load(os.path.join("checkpoints", f"{run}.pt"), map_location="cpu"))
    return m.to(dev or device()).eval(), cfg


_SPLIT_CACHE = {}


def split_arrays(root, split):
    if split not in _SPLIT_CACHE:
        _SPLIT_CACHE[split] = data.load_split(root, split)
    return _SPLIT_CACHE[split]


def make_loader(root, split, norm, batch_size=128, num_workers=None):
    """Plain, unshuffled loader with the validation transforms (resize + normalise)."""
    x, y = split_arrays(root, split)
    ds = data.DermDataset(x, y, data.get_transforms(False, False, norm))
    nw = NUM_WORKERS if num_workers is None else num_workers
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=torch.cuda.is_available())


def predict_run(run, root, split, dev=None):
    m, cfg = load_model(run, dev)
    logits, labels = ev.predict(m, make_loader(root, split, cfg["norm"]), dev or device())
    return logits, labels


# ---------------------------------------------------------------- Step 0

def step0_checkpoints(root, runs=None, tol_logit=1e-3):
    """Step 0: load every checkpoint, predict the validation set
    again and compare with the val_logits.npy saved during training.

    PASS for a run = all 193 predictions identical AND the largest logit
    difference < tol_logit (GPU floating-point noise only). A checkpoint that
    does not reproduce its own logits means the files do not belong together,
    and nothing should be built on it.
    """
    rows = []
    for run in runs or VAL_CHECK_RUNS:
        if not os.path.exists(f"checkpoints/{run}.pt"):
            rows.append({"run": run, "status": "MISSING checkpoint"})
            continue
        saved = np.load(f"results/{run}/val_logits.npy")
        y_saved = np.load(f"results/{run}/labels.npy")
        z, y = predict_run(run, root, "val")
        ok_lab = bool((y == y_saved).all())
        agree = float((z.argmax(1) == saved.argmax(1)).mean())
        maxdiff = float(np.abs(z - saved).max())
        m_new, m_old = ev.compute_metrics(z, y), ev.compute_metrics(saved, y_saved)
        d_metric = max(abs(m_new[k] - m_old[k]) for k in ("acc", "bal_acc", "macro_f1", "ece"))
        passed = ok_lab and agree == 1.0 and maxdiff < tol_logit
        rows.append({"run": run, "status": "PASS" if passed else "FAIL", "labels_match": ok_lab,
                     "argmax_agreement": agree, "max_abs_logit_diff": maxdiff,
                     "max_metric_diff": d_metric})
    df = pd.DataFrame(rows)
    os.makedirs("results/validation", exist_ok=True)
    df.to_csv("results/validation/step0_checkpoints.csv", index=False)
    print(df.to_string(index=False))
    print("STEP 0:", "PASSED" if (df["status"] == "PASS").all() else
          "NOT PASSED: fix FAIL / MISSING rows before going on (restore_checkpoint for B0/B1)")
    return df


def restore_checkpoint(run, root, tol=0.011):
    """Re-create a MISSING checkpoint by retraining with its saved config.

    Training runs in a temporary folder, so results.csv, configs/ and the
    official val_logits.npy are NOT touched. The new checkpoint is accepted
    only if its validation metrics match the official row within `tol`
    (about two images; same tolerance as in transfer_experiments.step0_compare).
    Only meant for the small B0/B1 models (about 4 minutes each).
    """
    cfg = run_config(run)
    overrides = {k: cfg[k] for k in train.DEFAULT_CONFIG if k in cfg}
    overrides["data_root"] = root
    here = os.getcwd()
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "configs"))
    shutil.copy("configs/norm_stats.json", os.path.join(tmp, "configs", "norm_stats.json"))
    os.chdir(tmp)
    try:
        train.run_experiment(overrides)
    finally:
        os.chdir(here)
    new = np.load(os.path.join(tmp, "results", run, "val_logits.npy"))
    old = np.load(f"results/{run}/val_logits.npy")
    y = np.load(f"results/{run}/labels.npy")
    mn, mo = ev.compute_metrics(new, y), ev.compute_metrics(old, y)
    diffs = {k: abs(mn[k] - mo[k]) for k in ("acc", "bal_acc", "macro_f1", "ece", "recall_mel")}
    ok = max(diffs.values()) <= tol
    print(f"[restore {run}] metric differences vs official row: "
          f"{ {k: round(v, 4) for k, v in diffs.items()} } -> {'ACCEPTED' if ok else 'REJECTED'}")
    os.makedirs("results/validation", exist_ok=True)
    if ok:
        shutil.copy(os.path.join(tmp, "checkpoints", f"{run}.pt"), f"checkpoints/{run}.pt")
        with open("results/validation/restored_checkpoints.txt", "a") as f:
            f.write(f"{run}: retrained {datetime.date.today()}, max metric diff {max(diffs.values()):.4f}\n")
    shutil.rmtree(tmp, ignore_errors=True)
    return ok


def train_b0_indep(root, seeds=(3, 4)):
    """Two more B0 copies, seeds 3 and 4, saved as model_id 'B0_indep'.

    Why: the baseline-difficult subset is DEFINED by B0 seeds 0-2. Measuring
    those same models on it is circular (they fail there by construction;
    Kriegeskorte et al., 2009). B0 seeds 3-4 have the same recipe but were not
    used to define the subset, so they give a fair baseline score on it.
    A separate model_id keeps them out of every 'B0 mean over seeds 0-2' table.
    """
    import transfer_experiments as transfer
    cfg = {"model_id": "B0_indep", "data_root": root,
           "description": "baseline CNN, plain CE (independent copy, difficult-case analysis)"}
    transfer.run(cfg, seeds)


# ------------------------------------------------------------ MC dropout

@torch.no_grad()
def mc_dropout_probs(model, loader, passes=MCD_PASSES, seed=MCD_SEED, dev=None):
    """MC dropout, computed exactly but ~30x faster.

    Our models have ONE dropout layer, right before the final Linear
    (models.verify_dropout_head checks this). Everything before it is
    deterministic in eval mode, so the 512-d backbone features are the same
    in every pass. We compute them once and repeat only Dropout -> Linear.
    This gives the same distribution as running the full network 30 times
    with models.enable_mc_dropout(model).
    Returns (passes, N, 7) softmax probabilities.
    """
    dev = dev or device()
    models.verify_dropout_head(model)
    model.eval()
    feats = torch.cat([model.backbone(x.to(dev)).float() for x, _ in loader])
    head = model.head
    head.train()                       # only Dropout behaves differently; the head has no BatchNorm
    torch.manual_seed(seed)
    out = torch.stack([head(feats).softmax(1) for _ in range(passes)])
    head.eval()
    return out.cpu().numpy().astype(np.float32)


def stage_mcd_val(root, seeds=SEEDS5):
    """MC dropout on the validation set for every B3 seed -> results/B3_seed{s}/val_mcd_probs.npy"""
    for s in seeds:
        m, cfg = load_model(f"B3_seed{s}")
        p = mc_dropout_probs(m, make_loader(root, "val", cfg["norm"]))
        np.save(f"results/B3_seed{s}/val_mcd_probs.npy", p)
        y = np.load(f"results/B3_seed{s}/labels.npy")
        print(f"B3_seed{s}: MC dropout val acc {(p.mean(0).argmax(1) == y).mean():.3f} "
              f"(deterministic {(np.load(f'results/B3_seed{s}/val_logits.npy').argmax(1) == y).mean():.3f})")


# -------------------------------------------------------- final test, ONCE

def _sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _committed(path):
    """True if `path` is in git and has no uncommitted changes."""
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path],
                                 capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path]).returncode == 0
        return tracked and clean
    except FileNotFoundError:
        return False


def final_test(root, allow_uncommitted=False, force=False):
    """The single test-set run (final evaluation).

    Guards:
      * configs/final_system.yaml must exist and be COMMITTED in git: the
        commit time proves every threshold was fixed before the test set was
        opened. (allow_uncommitted=True only for the unit test.)
      * if results/test/DONE.json exists the test was already run: refuse.
        (A crashed, unfinished run has no DONE.json and may be repeated: the
        frozen config is unchanged, so this changes no decision.)
    Saves raw test logits of every model and MC-dropout test probabilities;
    all numbers are then computed from these files by final_analysis.py.
    """
    assert os.path.exists(FINAL), "run calibration_and_decision.py first (it writes configs/final_system.yaml)"
    if not allow_uncommitted:
        assert _committed(FINAL), "commit and push configs/final_system.yaml BEFORE the test run"
    if os.path.exists(DONE) and not force:
        raise RuntimeError(f"the test set was already evaluated ({DONE}); use the saved files")
    os.makedirs(TEST_DIR, exist_ok=True)
    labels = None
    for run in TEST_RUNS:
        if not os.path.exists(f"checkpoints/{run}.pt"):
            print(f"[test] {run}: checkpoint missing, SKIPPED")
            continue
        z, y = predict_run(run, root, "test")
        labels = y if labels is None else labels
        assert (labels == y).all()
        np.save(os.path.join(TEST_DIR, f"{run}.npy"), z.astype(np.float32))
        print(f"[test] {run}: acc {(z.argmax(1) == y).mean():.3f}")
    np.save(os.path.join(TEST_DIR, "labels.npy"), labels)
    for s in SEEDS5:
        m, cfg = load_model(f"B3_seed{s}")
        np.save(os.path.join(TEST_DIR, f"B3_seed{s}_mcd.npy"),
                mc_dropout_probs(m, make_loader(root, "test", cfg["norm"])))
    json.dump({"time": datetime.datetime.now().isoformat(timespec="seconds"),
               "final_system_sha256": _sha256(FINAL),
               "runs": sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{TEST_DIR}/*.npy"))},
              open(DONE, "w"), indent=2)
    print("test logits saved. Now: import final_analysis; final_analysis.run_all()")


# --------------------------------------------------------- error analysis

def _member_models(cfg_final, dev=None):
    return [load_model(os.path.basename(p)[:-3], dev)[0] for p in cfg_final["members"]]


def ensemble_gradcam(members, image, target_class):
    """Grad-CAM of every ensemble member for the same class, averaged."""
    import gradcam
    maps, rgb = [], None
    for m in members:
        r = gradcam.gradcam(m, image, target_class=target_class)
        maps.append(r["heatmap"]); rgb = r["rgb"]
    h = np.mean(maps, axis=0)
    return h / h.max() if h.max() > 0 else h, rgb


def error_analysis(root, n_wrong=10, n_deferred=12, border_members=1):
    """Step 6: confident errors, deferred/uncertain images, border attention."""
    import yaml
    import matplotlib.pyplot as plt
    import gradcam
    import final_analysis as fa
    from scipy.stats import mannwhitneyu

    cfg = yaml.safe_load(open(FINAL))
    names = cfg["classes"]
    x, y = split_arrays(root, "test")
    P = fa.load_all()
    probs, action = P["final"], P["final_action"]
    members = _member_models(cfg)
    pred, conf = probs.argmax(1), probs.max(1)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results/test_analysis", exist_ok=True)

    # 1) the most confidently wrong test images
    wrong = np.where(pred != y)[0]
    top = wrong[np.argsort(-conf[wrong])][:n_wrong]
    fig, axes = plt.subplots(2, len(top), figsize=(2.1 * len(top), 4.6))
    rows = []
    for c, i in enumerate(top):
        h, rgb = ensemble_gradcam(members, x[i], int(pred[i]))
        b = gradcam.border_attention(h)
        rows.append({"test_index": int(i), "true": names[y[i]], "pred": names[pred[i]],
                     "confidence": float(conf[i]), "action": rl.ACTION_NAMES[int(action[i])],
                     "border_share": b})
        axes[0, c].imshow(rgb); axes[1, c].imshow(gradcam.overlay(rgb, h))
        axes[0, c].set_title(f"{names[y[i]]} -> {names[pred[i]]}\nconf {conf[i]:.2f}", fontsize=7)
        axes[1, c].set_title(f"border {b:.2f} | {['auto', 'defer', 'SUSP'][int(action[i])]}", fontsize=7)
        axes[0, c].axis("off"); axes[1, c].axis("off")
    fig.suptitle("Most confidently wrong test images (true -> predicted), ensemble Grad-CAM "
                 "for the predicted class", fontsize=9)
    fig.tight_layout(); fig.savefig("figures/confident_errors_gradcam.png", dpi=150); plt.close(fig)
    pd.DataFrame(rows).to_csv("results/test_analysis/confident_errors.csv", index=False)

    # 2) deferred images (or, if fewer than n_deferred, the least confident ones)
    rng = np.random.default_rng(0)
    deferred = np.where(action == rl.DEFER)[0]
    pool = deferred if len(deferred) >= n_deferred else np.where(rl.top_uncertain(probs, 0.10, cfg["uncertainty_score"]))[0]
    pick = rng.choice(pool, size=min(n_deferred, len(pool)), replace=False)
    sets = rl.lac_sets(probs, cfg["conformal_q_lac"])
    fig, axes = plt.subplots(2, int(np.ceil(len(pick) / 2)), figsize=(2.2 * np.ceil(len(pick) / 2), 5.2))
    for ax, i in zip(axes.ravel(), pick):
        top3 = np.argsort(-probs[i])[:3]
        ax.imshow(x[i]); ax.axis("off")
        ax.set_title(f"true {names[y[i]]}\n" + " ".join(f"{names[k]} {probs[i, k]:.2f}" for k in top3) +
                     f"\nset {{{','.join(names[k] for k in np.where(sets[i])[0])}}}", fontsize=6)
    fig.suptitle(("Deferred" if len(deferred) >= n_deferred else "Least confident (top 10%)") +
                 " test images: are they genuinely ambiguous?", fontsize=9)
    fig.tight_layout(); fig.savefig("figures/deferred_examples.png", dpi=150); plt.close(fig)

    # 3) border attention for EVERY test image (quantitative shortcut check)
    shares = np.array([gradcam.border_attention(ensemble_gradcam(members[:border_members], x[i],
                                                                 int(pred[i]))[0]) for i in range(len(y))])
    np.save("results/test_analysis/border_share.npy", shares)
    err = pred != y
    u = mannwhitneyu(shares[err], shares[~err])
    summ = {"uniform_reference": gradcam.uniform_border_share(),
            "median_correct": float(np.median(shares[~err])), "median_wrong": float(np.median(shares[err])),
            "share_above_uniform_correct": float((shares[~err] > gradcam.uniform_border_share()).mean()),
            "share_above_uniform_wrong": float((shares[err] > gradcam.uniform_border_share()).mean()),
            "mannwhitney_p": float(u.pvalue), "members_used": border_members}
    json.dump(summ, open("results/test_analysis/border_attention.json", "w"), indent=2)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.hist([shares[~err], shares[err]], bins=30, density=True, label=["correct", "wrong"], alpha=0.7)
    ax.axvline(gradcam.uniform_border_share(), color="k", ls="--", label="uniform map")
    ax.set_xlabel("share of Grad-CAM attention outside the central disc"); ax.legend(fontsize=7)
    ax.set_title(f"Border attention, test set (Mann-Whitney p = {u.pvalue:.3g})", fontsize=9)
    fig.tight_layout(); fig.savefig("figures/border_attention.png", dpi=150); plt.close(fig)
    print("error analysis done:", summ)
    return summ


def ood_check(ood_root, split="test", max_images=1000):
    """Stretch goal: clinical photos (e.g. MedIMeta 'skinl_photo') are a
    different kind of image. Does the final system's uncertainty go up?
    Reports, for msp / entropy / mutual information, the AUROC of telling
    dermoscopy test images (in-distribution) from the photos (out-of-distribution)."""
    import yaml
    from sklearn.metrics import roc_auc_score
    import final_analysis as fa
    cfg = yaml.safe_load(open(FINAL))
    xo, _ = data.load_split(ood_root, split)
    xo = xo[:max_images]
    ds = data.DermDataset(xo, np.zeros(len(xo), int), data.get_transforms(False, False, "imagenet"))
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=NUM_WORKERS)
    members = _member_models(cfg)
    if cfg["method"] == "ensemble":
        member_p = np.stack([ev.softmax(ev.predict(m, loader, device())[0]) for m in members])
    else:                                   # MC dropout: the "members" are the 30 dropout passes
        member_p = mc_dropout_probs(members[0], loader).astype(np.float64)
    p_ood = rl.scale_probs(member_p.mean(0), cfg["temperature"])
    P = fa.load_all()
    p_id, mp_id = P["final"], P["final_members"]
    res = {}
    for name, f_id, f_ood in [("1 - msp", 1 - rl.msp(p_id), 1 - rl.msp(p_ood)),
                              ("entropy", rl.entropy(p_id), rl.entropy(p_ood)),
                              ("mutual information", rl.mutual_information(mp_id), rl.mutual_information(member_p))]:
        score = np.r_[f_id, f_ood]
        res[name] = {"mean_in_dist": float(f_id.mean()), "mean_ood": float(f_ood.mean()),
                     "auroc_id_vs_ood": float(roc_auc_score(np.r_[np.zeros(len(f_id)), np.ones(len(f_ood))], score))}
    res["ood_deferral_or_flag_rate"] = float((rl.decide(p_ood, cfg["tau_malignant"], cfg["tau_conf"],
                                                        cfg["uncertainty_score"]) != rl.AUTO).mean())
    os.makedirs("results/test_analysis", exist_ok=True)
    json.dump(res, open("results/test_analysis/ood_check.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    return res
