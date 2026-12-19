# Transfer learning: notes

From: Moteba · Date: 10 Dec 2026

Everything is on GitHub (`main`) except the checkpoints. **Checkpoints (≈45 MB each): Kaggle dataset `p08-checkpoints`: https://www.kaggle.com/datasets/moteba/p08-checkpoints.** Read this fully; sections 4 and 5 matter for your choices.

## 1. What's done

| Item | Status | Where |
|---|---|---|
| Step 0: re-run of B0 seed 0 | **passed**, largest difference 0.001 (bal. acc) | reproduction notebook |
| B2a (frozen) ×3 seeds, B2a+ (MLP head) ×3 | done | `results/B2a_seed*`, `results/B2a_mlp_seed*` |
| B2b (fine-tuned) ×3 seeds | done | `results/B2b_seed*` |
| B3 tuning: 4 combinations × 2 seeds, every run recorded | done | `results/B3t_*`, `tables/tuning_runs.tex` |
| Final recipe frozen | done | `configs/B3_final.yaml`, `configs/model_selection_decisions.json` |
| B3 ×5 seeds (0–4), dropout p = 0.3 verified on all five | done | `checkpoints/B3_seed{0..4}.pt`, `results/B3_seed*/val_logits.npy` |
| Optional ViT (DeiT-small), 1 seed | done | `B3_vit_seed0` |
| Grad-CAM tool + `figures/gradcam_examples.png` | done and tested on a single uploaded image | `gradcam.py` |
| Report §4 part 1, §5 (+ `references_transfer_learning.bib`) | drafted with real numbers | `report/` |
| Tables (ablation, all tuning runs, parameters) | generated from `results.csv` | `tables/` |

Total GPU time of all 23 runs: about 137 minutes on a Kaggle T4.

## 2. Results (validation, mean ± std over seeds 0–2)

| Model | Acc | Bal. acc | Macro-F1 | ECE | Rec. mel | Rec. bcc | Rec. akiec |
|---|---|---|---|---|---|---|---|
| B0 (CE) | 0.810 ± 0.022 | 0.485 ± 0.037 | 0.524 ± 0.023 | 0.128 ± 0.031 | 0.635 ± 0.110 | 0.711 ± 0.192 | 0.292 ± 0.072 |
| B1 focal | 0.814 ± 0.005 | 0.490 ± 0.011 | 0.526 ± 0.007 | 0.210 ± 0.025 | 0.587 ± 0.055 | 0.822 ± 0.102 | 0.250 ± 0.000 |
| B1 weighted CE | 0.606 ± 0.005 | 0.642 ± 0.061 | 0.444 ± 0.025 | 0.082 ± 0.012 | 0.540 ± 0.055 | 0.600 ± 0.200 | 0.500 ± 0.125 |
| B2a frozen, linear head | 0.746 ± 0.010 | 0.394 ± 0.006 | 0.429 ± 0.004 | 0.077 ± 0.022 | 0.460 ± 0.027 | 0.400 ± 0.115 | 0.125 ± 0.125 |
| B2a+ frozen, MLP head | 0.765 ± 0.008 | 0.479 ± 0.052 | 0.511 ± 0.053 | 0.070 ± 0.016 | 0.460 ± 0.055 | 0.556 ± 0.039 | 0.208 ± 0.191 |
| **B2b fine-tuned** | **0.874 ± 0.003** | 0.793 ± 0.041 | **0.810 ± 0.022** | 0.082 ± 0.007 | 0.603 ± 0.073 | **0.911 ± 0.038** | 0.375 ± 0.000 |
| **B3 final** (B2b + augmentation, CE) | 0.850 ± 0.021 | **0.799 ± 0.042** | 0.733 ± 0.048 | 0.078 ± 0.011 | **0.746 ± 0.073** | 0.822 ± 0.102 | **0.417 ± 0.144** |

B3 over all five seeds: acc 0.841 ± 0.019, bal. acc 0.794 ± 0.033, macro-F1 0.729 ± 0.035, ECE 0.073 ± 0.011, recall mel 0.762, bcc 0.840, akiec 0.375. Per-seed macro-F1: 0.746, 0.679, 0.772, 0.730, 0.715. DeiT-small (1 seed, B3 recipe, retrained once on 19 Dec 2026 because the first checkpoint did not match its saved outputs): acc 0.907, bal. acc 0.872, macro-F1 0.862, ECE 0.077, recall mel 0.952 / bcc 0.800 / akiec 0.625.

**B3 decisions (rules fixed before the runs):** starting model B2b (macro-F1 0.810 vs 0.429). Loss: **plain cross-entropy** won (macro-F1 0.713 vs focal 0.701, logit-adjusted 0.695, weighted CE 0.692; 2 seeds each). The tie rule was not needed (lead 0.012 > 0.01). So **B3 = B2b + augmentation only: no imbalance loss survived validation.** This differs from the work division (which expected B3 to include Zohaa's loss); the report says so.

## 3. How to use my code

```python
import models, gradcam, transfer_experiments as transfer
recipe = transfer.load_recipe()                                   # configs/B3_final.yaml
m = models.build_model(recipe["model_name"], pretrained=False)   # "resnet18_ft"
m.load_state_dict(torch.load("checkpoints/B3_seed0.pt", map_location="cpu"))

# MC dropout: eval mode everywhere except the Dropout layers
models.enable_mc_dropout(m)
probs = torch.stack([m(x).softmax(1) for _ in range(30)]).mean(0)

# Grad-CAM, also for ONE uploaded image (path, PIL image or numpy array)
r = gradcam.gradcam(m, "uploaded.png")        # r["heatmap"], r["probs"], r["pred"], r["rgb"]
r = gradcam.gradcam(m, img, target_class=0)   # "what would make it say melanoma?"
over = gradcam.overlay(r["rgb"], r["heatmap"])
gradcam.border_attention(r["heatmap"])        # share of attention outside the centre
gradcam.uniform_border_share()                # reference value 0.80
```

- `models.verify_dropout_head(model)` raises an error if a model does not end in `Dropout → Linear(…,7)`.
- **Normalisation: ImageNet mean/std** for every B2/B3 model; `gradcam.preprocess` already does it, so the demo can pass raw images.
- Validation logits of every run: `results/<run>/val_logits.npy` with `labels.npy`, same order as `data.load_split(root, "val")`.
- `transfer_experiments.is_done(model_id, seed)` and `run(...)` skip finished runs. Do not re-run training in the working copy.

## 4. Things you must know

1. **The validation set is tiny** (193 images: 1 df, 3 vasc, 8 akiec; 21 mel, 15 bcc). One image is 0.5 accuracy points. **B2b vs B3 is not a clear difference:** B2b's higher macro-F1 (0.810 vs 0.733) comes almost entirely from the single dermatofibroma image (B2b F1 1.00 in all seeds; B3 labels 2–3 extra images as df, F1 0.47; this alone is 0.076 of the 0.077 gap). Balanced accuracy is equal (0.793 vs 0.799). B3 has higher melanoma recall (0.746 vs 0.603, about 3 images), B2b higher BCC recall (0.911 vs 0.822) and benign-keratosis F1 (0.831 vs 0.668). Do not rank them by macro-F1 alone.
2. **The final system uses B3 ×5, as planned.** If you want to compare with B2b as ensemble base, B2b has only 3 seeds; train seeds 3–4 with `transfer.run(transfer.B2B, (3, 4))` (~7 min), and fix the choice rule BEFORE you look at test data.
3. **Calibration:** all pretrained models have ECE ≈ 0.07–0.08 (B0 0.128, B1 focal 0.210). NLL: B3 0.486, B2b 0.563; Brier: B3 0.229, B2b 0.205. Temperature scaling still has to be checked, not assumed.
4. **Ensemble diversity is limited:** the five B3 members share the same pretrained backbone and differ only in head initialisation, data order and augmentation. MC dropout vs ensemble may therefore be closer than expected.
5. **Early stopping / best epoch** is chosen on validation macro-F1 (a noisy criterion with 193 images), so validation numbers of B2b/B3 are slightly optimistic. B2b's best epochs were 5, 6, 7 (it hits 100 % train accuracy by epoch ~10); B3's best epochs were 14, 5, 13, 7, 6 for seeds 0–4.
6. **Frozen BatchNorm** (B2a): the backbone stays in eval mode during training. B2b/B3 train BatchNorm normally. `enable_mc_dropout` keeps BatchNorm in eval mode in both cases.
7. **Malignant → benign rate (validation):** B2b 0.242, B3 0.265 (mean of seeds 0–2). Macro-AUROC 0.974 vs 0.977.
8. **Grad-CAM check (6 validation images, B3 seed 0):** attention is on the lesion in all six, including the 3 confident errors; border share 0.45–0.69 (uniform map = 0.80). Six images prove nothing in general: repeat it on your 10 most confidently wrong test images.
9. **Parameter counts:** `n_parameters` = trainable, `n_parameters_total` = all (B2a: 3,591 of 11,180,103).
10. `train.py` is backward compatible: with the old config keys, B0/B1 reproduce bit-for-bit (unit-tested), and a fresh B0 seed 0 matched `results.csv` within 0.001.

## 5. What didn't work / was not obvious (for the report)

- **Frozen features are worse than the from-scratch baseline** (B2a macro-F1 0.429 vs B0 0.524); an MLP head only reaches baseline level (0.511 ± 0.053, unstable across seeds).
- **No imbalance loss helped on the pretrained model.** Focal: lower balanced accuracy (0.723) and worse ECE. Weighted CE and logit-adjusted CE: higher balanced accuracy (0.815, 0.814) but lower accuracy and macro-F1, which looks like over-predicting rare classes. Logit adjustment was very unstable across seeds (melanoma recall 0.905 vs 0.524). All of this rests on 2 seeds and 193 images.
- **Augmentation did not raise macro-F1** (0.810 → 0.733) for the reason in §4.1; it did raise melanoma recall.
- **Fine-tuning overfits within ~10 epochs** (train accuracy 100 %, validation loss rising); early stopping was essential.
- Kaggle sessions reset once and the first set of runs was lost; the second set reproduced the first to three decimals, which supports the reproducibility claim.
- One self-test cell in my notebook failed in the first run only because of how it called the test file (`tests` is not a package). The call is fixed in the pushed notebook; the tests themselves pass.

## 6. Open

- The report text assumes the LaTeX labels `sec:baseline`, `sec:dataset`, `sec:approach2`, `sec:errors`; rename if yours differ. `\input{tables/...}` expects the `tables/` folder and `figures/gradcam_examples.png` in the Overleaf project.
- Add `report/references_transfer_learning.bib` to Overleaf and **check every entry against its publisher page** (page numbers were written from memory).
- Confirm the real deadline (Week 14 vs 15) with the instructor.
