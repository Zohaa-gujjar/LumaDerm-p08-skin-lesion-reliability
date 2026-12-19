"""
Tests for models.py, train.py and gradcam.py.  Run with:

    python tests/test_models_and_training.py                 # needs the repo on the path
    FAKE_DERM=/path/to/folder python tests/test_models_and_training.py

Everything runs on CPU in about a minute, with random weights (pretrained=False,
so no download) and a tiny fake dataset in the MedIMeta folder format. The test
checks that the code WORKS, not that it gives good accuracy.
"""

import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
FAKE = os.environ.get("FAKE_DERM", "")


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def test_models():
    import torch.nn as nn
    from models import build_model, count_parameters, verify_dropout_head, enable_mc_dropout, BaselineCNN
    for name, n_head in [("resnet18_frozen", 512 * 7 + 7),
                         ("resnet18_frozen_mlp", 512 * 256 + 256 + 256 * 7 + 7),
                         ("resnet18_ft", None)]:
        m = build_model(name, pretrained=False)
        check(f"{name}: Dropout(0.3) right before final Linear", verify_dropout_head(m) == 0.3)
        check(f"{name}: output shape", m(torch.randn(2, 3, 224, 224)).shape == (2, 7))
        if n_head:
            check(f"{name}: only the head is trainable ({n_head})", count_parameters(m) == n_head)
        else:
            check(f"{name}: everything trainable", count_parameters(m) == count_parameters(m, False))

    # frozen BatchNorm must not drift during training
    m = build_model("resnet18_frozen", pretrained=False)
    bn = m.backbone.bn1
    before = bn.running_mean.clone()
    m.train()
    check("frozen: head in train mode, backbone in eval mode",
          m.head.training and not m.backbone.training)
    m(torch.randn(4, 3, 224, 224) + 3)
    check("frozen: BN running mean unchanged after a train-mode forward",
          torch.equal(before, bn.running_mean))
    ft = build_model("resnet18_ft", pretrained=False).train()
    before = ft.backbone.bn1.running_mean.clone()
    ft(torch.randn(4, 3, 224, 224) + 3)
    check("fine-tune: BN running mean DOES update", not torch.equal(before, ft.backbone.bn1.running_mean))

    # MC dropout helper
    enable_mc_dropout(ft)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a, b = ft(x), ft(x)
    check("enable_mc_dropout: two passes differ", not torch.allclose(a, b))
    ft.eval()
    with torch.no_grad():
        check("eval: two passes identical", torch.allclose(ft(x), ft(x)))

    # the rule is really checked
    bad = build_model("resnet18_ft", pretrained=False)
    bad.head = nn.Sequential(nn.Linear(512, 7))
    try:
        verify_dropout_head(bad); ok = False
    except AssertionError:
        ok = True
    check("verify_dropout_head rejects a head without dropout", ok)
    check("baseline unchanged", isinstance(build_model("baseline_cnn"), BaselineCNN))
    try:
        import timm  # noqa
        v = build_model("deit_small_ft", pretrained=False)
        check("deit_small: output shape + dropout head", v(torch.randn(1, 3, 224, 224)).shape == (1, 7)
              and verify_dropout_head(v) == 0.3)
    except ImportError:
        print("SKIP deit_small (timm not installed)")


def test_losses_and_optim():
    import train
    from models import build_model
    y = np.array([0] * 50 + [1] * 30 + [2] * 10 + [3] * 5 + [4] * 3 + [5] * 1 + [6] * 1)
    logits = torch.randn(len(y), 7)
    t = torch.from_numpy(y)
    ce = torch.nn.functional.cross_entropy(logits, t)
    check("logit-adjusted with tau=0 equals CE",
          torch.allclose(train.make_loss("logit_adjusted", y, la_tau=0.0)(logits, t), ce, atol=1e-6))
    la = train.make_loss("logit_adjusted", y, la_tau=1.0)
    check("logit-adjusted tau=1 differs from CE", abs(la(logits, t).item() - ce.item()) > 1e-3)
    prior = np.bincount(y, minlength=7) / len(y)
    check("adjustment is tau*log(prior)", np.allclose(la.adjust.numpy(), np.log(prior), atol=1e-5))

    cfg = dict(train.DEFAULT_CONFIG)
    base = build_model("baseline_cnn")
    opt = train.make_optimizer(base, cfg)
    check("B0 path: plain Adam, one group, lr 1e-3",
          type(opt) is torch.optim.Adam and len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == 1e-3)

    m = build_model("resnet18_ft", pretrained=False)
    cfg.update(optimizer="adamw", lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4)
    opt = train.make_optimizer(m, cfg)
    names = {g["name"]: g for g in opt.param_groups}
    check("AdamW: groups backbone/backbone_nodecay/head/head_nodecay",
          set(names) == {"backbone", "backbone_nodecay", "head", "head_nodecay"})
    check("AdamW: lrs 1e-4 backbone, 1e-3 head",
          names["backbone"]["lr"] == 1e-4 and names["head"]["lr"] == 1e-3)
    check("AdamW: no decay on biases/BN", names["backbone_nodecay"]["weight_decay"] == 0.0
          and names["backbone"]["weight_decay"] == 1e-4)
    n_in = sum(len(g["params"]) for g in opt.param_groups)
    check("AdamW: every trainable tensor is in exactly one group",
          n_in == len([p for p in m.parameters() if p.requires_grad]))
    fr = build_model("resnet18_frozen", pretrained=False)
    cfg.update(optimizer="adam", lr_backbone=None, lr_head=None, weight_decay=0.0)
    opt = train.make_optimizer(fr, cfg)
    check("frozen model: optimizer sees only the head",
          sum(p.numel() for g in opt.param_groups for p in g["params"]) == 512 * 7 + 7)

    cfg.update(optimizer="adamw", lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4,
               scheduler="cosine", warmup_epochs=1, epochs=10)
    opt = train.make_optimizer(m, cfg)
    sch = train.make_scheduler(opt, cfg)
    seen = []
    for _ in range(10):
        seen.append(train.current_lrs(opt)["lr_head"]); sch.step()
    check("cosine: warm-up epoch is half the base lr", abs(seen[0] - 0.5e-3) < 1e-9)
    check("cosine: peak at base lr right after warm-up", abs(seen[1] - 1e-3) < 1e-9)
    check("cosine: decreasing afterwards, ends small", all(a >= b for a, b in zip(seen[1:], seen[2:])) and seen[-1] < 1.5e-4)


def test_gradcam():
    import gradcam
    from models import build_model
    from PIL import Image
    img = (np.random.default_rng(0).random((224, 224, 3)) * 255).astype(np.uint8)
    for name in ["resnet18_frozen", "resnet18_ft"]:
        m = build_model(name, pretrained=False)
        for method in ["gradcam", "gradcam++"]:
            r = gradcam.gradcam(m, img, method=method)
            hm = r["heatmap"]
            check(f"{name}/{method}: heatmap 224x224 in [0,1], probs sum to 1",
                  hm.shape == (224, 224) and hm.min() >= 0 and hm.max() <= 1 + 1e-6
                  and abs(r["probs"].sum() - 1) < 1e-4)
        check(f"{name}: model mode restored", m.training is True)
    m = build_model("resnet18_ft", pretrained=False)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "upload.png"); Image.fromarray(img).save(p)
        r1 = gradcam.gradcam(m, p)
        r2 = gradcam.gradcam(m, Image.fromarray(img))
        check("uploaded file path and PIL image give the same result",
              np.allclose(r1["heatmap"], r2["heatmap"], atol=1e-5))
    r3 = gradcam.gradcam(m, img, target_class=(r1["pred"] + 1) % 7)
    check("target_class is respected", r3["target"] == (r1["pred"] + 1) % 7)
    check("overlay shape", gradcam.overlay(r1["rgb"], r1["heatmap"]).shape == (224, 224, 3))
    uniform = np.ones((224, 224))
    check("border_attention of a uniform map matches uniform_border_share (0.80)",
          abs(gradcam.border_attention(uniform) - gradcam.uniform_border_share()) < 0.02
          and abs(gradcam.uniform_border_share() - 0.804) < 0.01)
    centre = np.zeros((224, 224)); centre[96:128, 96:128] = 1
    check("border_attention of a central blob is 0", gradcam.border_attention(centre) == 0.0)


def test_end_to_end():
    assert FAKE, "set FAKE_DERM to the fake dataset folder"
    import data
    import train
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        os.makedirs("configs")
        tr_x, _ = data.load_split(FAKE, "train")
        data.compute_norm_stats(tr_x)
        common = dict(data_root=FAKE, batch_size=16, num_workers=0, amp=False, pretrained=False, epochs=3)

        # B2b-style run: AdamW, two LRs, cosine, early stopping
        train.run_experiment({**common, "model_id": "T2b", "model_name": "resnet18_ft", "norm": "imagenet",
                              "optimizer": "adamw", "lr_backbone": 1e-4, "lr_head": 1e-3, "weight_decay": 1e-4,
                              "scheduler": "cosine", "warmup_epochs": 1, "patience": 2,
                              "loss": "logit_adjusted", "augment": True, "description": "test"})
        for f in ["checkpoints/T2b_seed0.pt", "configs/T2b_seed0.json", "results/T2b_seed0/val_logits.npy",
                  "results/T2b_seed0/labels.npy", "results/T2b_seed0/history.csv",
                  "results/T2b_seed0/learning_curves.png", "results/results.csv"]:
            check(f"B2b-style run wrote {f}", os.path.exists(f))
        h = pd.read_csv("results/T2b_seed0/history.csv")
        check("history has lr columns and 1-3 epochs", {"lr_backbone", "lr_head"} <= set(h.columns) and 1 <= len(h) <= 3)
        check("val logits shape (42, 7)", np.load("results/T2b_seed0/val_logits.npy").shape == (42, 7))

        # B2a-style run: frozen backbone, plain Adam on the head
        import models
        before = None
        train.run_experiment({**common, "model_id": "T2a", "model_name": "resnet18_frozen", "norm": "imagenet",
                              "description": "test"})
        m = models.build_model("resnet18_frozen", pretrained=False)
        m.load_state_dict(torch.load("checkpoints/T2a_seed0.pt", map_location="cpu"))
        check("frozen run saved a loadable checkpoint", True)

        # the backbone really stayed frozen: same init seed -> identical backbone weights
        torch.manual_seed(0)
        ref = models.build_model("resnet18_frozen", pretrained=False)
        # (set_seed(0) is called inside run_experiment before the model is built)
        import utils
        utils.set_seed(0)
        ref = models.build_model("resnet18_frozen", pretrained=False)
        same = all(torch.equal(ref.state_dict()[k], m.state_dict()[k])
                   for k in ref.state_dict() if k.startswith("backbone."))
        check("frozen backbone weights AND BN statistics unchanged by training", same)

        # the baseline still runs through the same loop
        train.run_experiment({**common, "model_id": "T0", "description": "baseline test"})
        check("B0 path still works", os.path.exists("results/T0_seed0/val_logits.npy"))
        rows = pd.read_csv("results/results.csv")
        check("one row per run in results.csv", len(rows) == 3)

        # Grad-CAM figure from the saved logits
        import gradcam
        x, y = data.load_split(FAKE, "val")
        logits = np.load("results/T2b_seed0/val_logits.npy")
        m = models.build_model("resnet18_ft", pretrained=False)
        m.load_state_dict(torch.load("checkpoints/T2b_seed0.pt", map_location="cpu"))
        idx = gradcam.plot_gradcam_examples(m, x, y, logits, "figures/gradcam_examples.png")
        check("gradcam_examples.png written", os.path.exists("figures/gradcam_examples.png") and len(idx) >= 3)


if __name__ == "__main__":
    test_models()
    test_losses_and_optim()
    test_gradcam()
    test_end_to_end()
    print("\nALL MODEL AND TRAINING TESTS PASSED")
