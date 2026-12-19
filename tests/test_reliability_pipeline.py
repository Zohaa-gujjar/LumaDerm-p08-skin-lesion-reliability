"""
Tests for reliability.py, calibration_and_decision.py, gpu_evaluation.py,
final_analysis.py.   Run:   python tests/test_reliability_pipeline.py        (CPU, ~3-6 min)

Part 1 checks the MATHS on synthetic data where the right answer is known
(temperature recovery, conformal guarantees, decision priority, bootstrap...).
Part 2 runs the WHOLE reliability pipeline end to end on a tiny fake dataset in
the MedIMeta folder format, with random-weight models (no downloads):
Step 0, checkpoint restore, B0_indep, MC dropout, validation stage, the
one-time test run, the analysis, error analysis and the OOD check. It checks
that everything runs and writes its files, not that the numbers are good.
"""

import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.environ.setdefault("EVAL_NUM_WORKERS", "0")

import evaluate as ev          # noqa: E402
import reliability as rl       # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def synthetic(n, rng, scale=3.0):
    """True logits and labels drawn from them: a perfectly calibrated 'model'."""
    z = rng.normal(size=(n, 7)) * scale
    p = ev.softmax(z)
    y = np.array([rng.choice(7, p=row) for row in p])
    return z, y


# ================================================================= part 1

def test_temperature():
    rng = np.random.default_rng(0)
    z, y = synthetic(4000, rng)
    t = rl.fit_temperature(z * 2.0, y)              # over-confident by a factor 2
    check(f"fit_temperature recovers T=2 (got {t:.2f})", abs(t - 2.0) < 0.15)
    t = rl.fit_temperature(z * 0.5, y)              # under-confident
    check(f"fit_temperature recovers T=0.5 (got {t:.2f})", abs(t - 0.5) < 0.05)
    check("scaling never changes the argmax", (rl.scale_logits(z, 3.7).argmax(1) == z.argmax(1)).all())
    p = ev.softmax(z)
    check("scale_probs(p, 1) == p", np.allclose(rl.scale_probs(p, 1.0), p))
    check("scale_probs matches scale_logits", np.allclose(rl.scale_probs(p, 2.0), ev.softmax(z / 2.0)))


def test_conformal_guarantees():
    rng = np.random.default_rng(1)
    cov_lac, cov_aps, rec, size = [], [], [], []
    for trial in range(200):
        z, y = synthetic(400, rng)
        p = ev.softmax(z)
        cal, new = np.arange(200), np.arange(200, 400)
        q = rl.lac_threshold(p[cal], y[cal], 0.1)
        cov_lac.append(rl.set_metrics(rl.lac_sets(p[new], q), y[new])["coverage"])
        size.append(rl.lac_sets(p[new], q).sum(1).mean())
        q = rl.aps_threshold(p[cal], y[cal], 0.1)
        cov_aps.append(rl.set_metrics(rl.aps_sets(p[new], q), y[new])["coverage"])
        tau, info = rl.malignancy_threshold(p[cal], y[cal], 0.9)
        mal = np.isin(y[new], rl.MALIGNANT)
        rec.append((rl.malignant_score(p[new])[mal] >= tau).mean())
    check(f"LAC average coverage >= 0.90 (got {np.mean(cov_lac):.3f})", np.mean(cov_lac) >= 0.895)
    check(f"APS average coverage >= 0.90 (got {np.mean(cov_aps):.3f})", np.mean(cov_aps) >= 0.895)
    check(f"malignancy flag average recall >= 0.90 (got {np.mean(rec):.3f})", np.mean(rec) >= 0.895)
    check("sets are never empty", rl.lac_sets(np.full((3, 7), 1 / 7), 0.0).sum(1).min() >= 1)
    tau, info = rl.malignancy_threshold(np.eye(7)[[0] * 44], np.zeros(44, int), 0.9)
    check("k = floor((44+1)*0.1) = 4", info["k"] == 4 and info["guarantee"])


def test_decision_layer():
    p = np.array([[0.30, 0.50, 0.05, 0.05, 0.05, 0.03, 0.02],     # mal score 0.40, unsure
                  [0.02, 0.95, 0.01, 0.00, 0.01, 0.01, 0.00],     # confident nevus
                  [0.05, 0.40, 0.00, 0.00, 0.35, 0.10, 0.10],     # unsure, low malignant score
                  [0.60, 0.30, 0.02, 0.02, 0.03, 0.02, 0.01]])    # top class melanoma
    a = rl.decide(p, tau_mal=0.35, tau_conf=0.6, kind="msp")
    check("priority: suspicious beats defer", a[0] == rl.SUSPICIOUS)
    check("confident benign -> auto", a[1] == rl.AUTO)
    check("unsure, low malignant score -> defer", a[2] == rl.DEFER)
    check("top class malignant -> suspicious even below tau", rl.decide(p, 0.99, 0.0)[3] == rl.SUSPICIOUS)
    y = np.array([0, 1, 4, 0])
    s = rl.system_metrics(p, y, a)
    check("system metrics: both cancers caught", s["malignant_caught"] == 1.0 and s["malignant_auto_cleared"] == 0)
    m = rl.metrics_at_coverage_safe(p, y, 0.5)
    check("safe recall >= strict recall", m["malignant_safe"] >= m["malignant_recall"])


def test_uncertainty_and_stats():
    rng = np.random.default_rng(2)
    z, y = synthetic(300, rng)
    p = ev.softmax(z)
    check("MI = 0 when all members agree", np.allclose(rl.mutual_information(np.stack([p, p, p])), 0, atol=1e-9))
    q = ev.softmax(rng.normal(size=z.shape) * 3)
    check("MI > 0 when members disagree", rl.mutual_information(np.stack([p, q])).mean() > 0.05)
    r = rl.paired_bootstrap(y, p, p, {"acc": rl.m_acc}, n_boot=200)["acc"]
    check("bootstrap of a model against itself: diff 0", r["diff"] == 0 and r["diff_ci"] == [0.0, 0.0])
    worse = p.copy(); worse[:, 1] += 5          # predict nevus always
    r = rl.paired_bootstrap(y, worse, p, {"bal_acc": rl.m_bal_acc}, n_boot=200)["bal_acc"]
    check("bootstrap finds a real difference (CI > 0)", r["diff_ci"][0] > 0)
    check("fast bal_acc == sklearn", abs(rl.m_bal_acc(p, y) - ev.compute_metrics(z, y)["bal_acc"]) < 1e-12)
    check("fast macro_f1 == sklearn", abs(rl.m_macro_f1(p, y) - ev.compute_metrics(z, y)["macro_f1"]) < 1e-12)
    check("mal_as_benign == evaluate.py",
          abs(rl.m_mal_as_benign(p, y) - ev.compute_metrics(z, y)["mal_as_benign"]) < 1e-12)
    b0 = [np.array([[0.6, 0.4, 0, 0, 0, 0, 0], [0.9, 0.1, 0, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0, 0]])]
    d = rl.baseline_difficult(b0, np.array([0, 0, 0]))
    check("difficult rule: margin 0.2 = difficult, 0.8 = easy, wrong = difficult", list(d) == [True, False, True])


def test_fast_mc_dropout():
    import torch
    import models
    from torch.utils.data import DataLoader, TensorDataset
    import gpu_evaluation as gpu
    torch.manual_seed(0)
    m = models.build_model("resnet18_ft", pretrained=False).eval()
    x = torch.randn(6, 3, 64, 64)
    loader = DataLoader(TensorDataset(x, torch.zeros(6, dtype=torch.long)), batch_size=3)
    fast = gpu.mc_dropout_probs(m, loader, passes=400, seed=0, dev=torch.device("cpu"))
    models.enable_mc_dropout(m)
    with torch.no_grad():
        slow = torch.stack([m(x).softmax(1) for _ in range(400)]).numpy()
    m.eval()
    check("fast MC dropout: passes differ", fast.std(0).mean() > 0)
    check(f"fast MC dropout mean == full-network MC dropout mean (diff {np.abs(fast.mean(0) - slow.mean(0)).max():.4f})",
          np.abs(fast.mean(0) - slow.mean(0)).max() < 0.02)
    check("head back in eval mode afterwards", not m.head.training)


# ================================================================= part 2

def make_fake_medimeta(root, n_per_class=(12, 10, 10), size=64, seed=0):
    """A tiny dataset in the MedIMeta 'derm' folder format.
    Images are 64x64 (models do not care; transforms resize to 224)."""
    import h5py
    import yaml
    rng = np.random.default_rng(seed)
    labels, splits = [], {"train": [], "val": [], "test": []}
    i = 0
    for split, n in zip(["train", "val", "test"], n_per_class):
        for c in range(7):
            for _ in range(n):
                labels.append(c); splits[split].append(i); i += 1
    imgs = rng.integers(0, 255, size=(i, size, size, 3), dtype=np.uint8)
    for k, c in enumerate(labels):                  # a weak class signal
        imgs[k, :, :, c % 3] = np.clip(imgs[k, :, :, c % 3].astype(int) + 20 * c, 0, 255)
    os.makedirs(os.path.join(root, "splits")); os.makedirs(os.path.join(root, "task_labels"))
    with h5py.File(os.path.join(root, "images.hdf5"), "w") as f:
        f["images"] = imgs
    np.save(os.path.join(root, "task_labels", "disease category.npy"), np.array(labels))
    for s, idx in splits.items():
        open(os.path.join(root, "splits", f"{s}.txt"), "w").write("\n".join(f"images/{j:06d}.tiff" for j in idx))
    yaml.safe_dump({"tasks": [{"task_name": "disease category", "labels": {k: f"c{k}" for k in range(7)}}]},
                   open(os.path.join(root, "info.yaml"), "w"))


def test_pipeline_end_to_end():
    import torch
    import pandas as pd
    import data
    import models
    import train
    import gpu_evaluation as gpu

    work = tempfile.mkdtemp()
    fake = os.path.join(work, "derm")
    make_fake_medimeta(fake)
    repo_copy = os.path.join(work, "repo")
    os.makedirs(repo_copy)
    for f in ["classes.json"]:
        shutil.copy(os.path.join(REPO, f), repo_copy)
    os.makedirs(os.path.join(repo_copy, "configs")); os.makedirs(os.path.join(repo_copy, "results"))
    shutil.copy(os.path.join(REPO, "configs", "p3_rules.yaml"), os.path.join(repo_copy, "configs"))
    here = os.getcwd()
    os.chdir(repo_copy)
    try:
        data.DERM_PATH = fake
        train.DEFAULT_CONFIG.update(data_root=fake, num_workers=0, amp=False, pretrained=False, epochs=1)
        tr_x, _ = data.load_split(fake, "train")
        data.compute_norm_stats(tr_x)

        # fake training outputs: random-weight checkpoints + their val logits + configs + rows
        names = {"B0": "baseline_cnn", "B1_focal": "baseline_cnn", "B1_wce": "baseline_cnn",
                 "B2a": "resnet18_frozen", "B2a_mlp": "resnet18_frozen_mlp", "B2b": "resnet18_ft",
                 "B3": "resnet18_ft", "B3_vit": "deit_small_ft"}
        os.makedirs("checkpoints")
        for run in gpu.VAL_CHECK_RUNS:
            mid, s = run.rsplit("_seed", 1)
            torch.manual_seed(int(s) + 10 * len(mid))
            m = models.build_model(names[mid], pretrained=False)
            torch.save(m.state_dict(), f"checkpoints/{run}.pt")
            norm = "dataset" if names[mid] == "baseline_cnn" else "imagenet"
            cfg = {**train.DEFAULT_CONFIG, "model_id": mid, "seed": int(s), "model_name": names[mid], "norm": norm}
            json.dump(cfg, open(f"configs/{run}.json", "w"))
            z, y = ev.predict(m.eval(), gpu.make_loader(fake, "val", norm), torch.device("cpu"),
                              save_path=f"results/{run}/val_logits.npy")
            ev.log_result(mid, "fake", int(s), ev.compute_metrics(z, y))

        df = gpu.step0_checkpoints(fake)
        check("Step 0 passes on matching files", (df.status == "PASS").all())
        bad = np.load("results/B2b_seed0/val_logits.npy"); bad[0] += 5
        np.save("results/B2b_seed0/val_logits.npy", bad)
        df = gpu.step0_checkpoints(fake, runs=["B2b_seed0"])
        check("Step 0 catches logits that do not belong to the checkpoint", (df.status == "FAIL").all())
        bad[0] -= 5; np.save("results/B2b_seed0/val_logits.npy", bad)
        os.rename("checkpoints/B1_wce_seed2.pt", "checkpoints/_x.pt")
        df = gpu.step0_checkpoints(fake, runs=["B1_wce_seed2"])
        check("Step 0 reports a missing checkpoint", df.status.iloc[0].startswith("MISSING"))
        rows_before = len(pd.read_csv("results/results.csv"))
        gpu.restore_checkpoint("B1_wce_seed2", fake)
        check("restore_checkpoint does not touch results.csv",
              len(pd.read_csv("results/results.csv")) == rows_before)
        os.rename("checkpoints/_x.pt", "checkpoints/B1_wce_seed2.pt")

        gpu.train_b0_indep(fake)
        check("B0_indep seeds 3, 4 trained", all(os.path.exists(f"checkpoints/B0_indep_seed{s}.pt") for s in (3, 4)))
        gpu.stage_mcd_val(fake)
        check("MC dropout val files (30, n, 7)", np.load("results/B3_seed0/val_mcd_probs.npy").shape == (30, 70, 7))

        import calibration_and_decision
        calibration_and_decision.run()
        check("final_system.yaml written", os.path.exists("configs/final_system.yaml"))
        check("B4/B5 rows logged", {"B4", "B5_ens", "B5_mcd"} <= set(pd.read_csv("results/results.csv").model_id))
        n_rows = len(pd.read_csv("results/results.csv"))
        calibration_and_decision.run()
        check("re-running the validation stage adds no duplicate rows",
              len(pd.read_csv("results/results.csv")) == n_rows)

        try:
            gpu.final_test(fake)
            refused = False
        except AssertionError:
            refused = True
        check("final_test refuses an uncommitted final_system.yaml", refused)
        gpu.final_test(fake, allow_uncommitted=True)
        check("test logits + DONE.json written", os.path.exists("results/test/DONE.json"))
        try:
            gpu.final_test(fake, allow_uncommitted=True)
            refused = False
        except RuntimeError:
            refused = True
        check("final_test refuses to run twice", refused)

        import final_analysis
        final_analysis.run_all()
        for f in ["results/final_test_results.csv", "results/test_analysis/bootstrap.csv",
                  "results/test_analysis/system_test.json", "results/test_analysis/conformal_test.json",
                  "results/test_analysis/difficult_cases.json", "tables/test_main.tex",
                  "tables/bootstrap.tex", "tables/per_class.tex", "tables/baseline_difficult.tex",
                  "tables/coverage.tex", "figures/confusion_B0_vs_final_test.png",
                  "figures/risk_coverage_test.png", "figures/conformal_set_sizes_test.png"]:
            check(f"analysis wrote {f}", os.path.exists(f))
        gpu.error_analysis(fake, n_wrong=4, n_deferred=4)
        for f in ["figures/confident_errors_gradcam.png", "figures/deferred_examples.png",
                  "figures/border_attention.png", "results/test_analysis/border_attention.json"]:
            check(f"error analysis wrote {f}", os.path.exists(f))
        gpu.ood_check(fake, split="train", max_images=30)
        check("OOD check wrote its file", os.path.exists("results/test_analysis/ood_check.json"))
    finally:
        os.chdir(here)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    test_temperature()
    test_conformal_guarantees()
    test_decision_layer()
    test_uncertainty_and_stats()
    test_fast_mc_dropout()
    if "--quick" not in sys.argv:
        test_pipeline_end_to_end()
    print("\nALL RELIABILITY TESTS PASSED")
