# HANDOFF_2 — Person 2 → Person 3

From: Moteba (Person 2) · Date: ____

Lines marked **[FILL]** can only be completed after the GPU runs (`notebooks/moteba_person2.ipynb`). Everything else is already true of the code.

## 1. What's done

| Item | Status | Where |
|---|---|---|
| Step 0: B0 seed 0 re-check | [FILL] passed / failed, largest diff ____ | notebook, Step 0 cell |
| B2a (frozen) ×3 seeds, B2a+ MLP head ×3 | [FILL] | `results/B2a_seed*`, `results/B2a_mlp_seed*` |
| B2b (fine-tuned) ×3 seeds | [FILL] | `results/B2b_seed*` |
| B3 tuning: 4 combinations × 2 seeds, **all recorded** | [FILL] | `results/B3t_*`, `tables/tuning_runs.tex` |
| Final recipe frozen | [FILL] | `configs/B3_final.yaml`, `configs/p2_decisions.json` |
| B3 ×5 seeds (0–4) | [FILL] | `checkpoints/B3_seed{0..4}.pt`, `results/B3_seed*/val_logits.npy` |
| Optional ViT (DeiT-small), 1 seed | [FILL] done / skipped | `B3_vit_seed0` |
| Grad-CAM tool + `figures/gradcam_examples.png` | code done and unit-tested; figure [FILL] | `gradcam.py` |
| Report §4 part 1, §5 | text written; `\todo{}` marks the sentences that need numbers | `report/` |
| Tables (ablation, all tuning runs, parameters) | generated from `results.csv` | `tables/` |

**Checkpoints (not in git):** Kaggle dataset **[FILL link]**, ~45 MB per ResNet checkpoint.

## 2. Results (validation, mean ± std over seeds 0–2)

**[FILL]** paste `tables/ablation_B0_B3.csv` here. Rows: B0, B1 focal, B1 wCE, B2a, B2a+, B2b, B3.

B3 recipe chosen: **[FILL]** (starting model ____, loss ____). Was the tie rule needed? ____

## 3. How to use my code

```python
import models, gradcam
m = models.build_model("resnet18_ft", pretrained=False)          # B2b / B3 architecture
m.load_state_dict(torch.load("checkpoints/B3_seed0.pt", map_location="cpu"))

# MC dropout (Step 2 of your plan): eval mode everywhere except the Dropout layers
models.enable_mc_dropout(m)
probs = torch.stack([m(x).softmax(1) for _ in range(30)]).mean(0)

# Grad-CAM, also for ONE uploaded image (path, PIL image or numpy array)
r = gradcam.gradcam(m, "uploaded.png")        # r["heatmap"], r["probs"], r["pred"], r["rgb"]
r = gradcam.gradcam(m, img, target_class=0)   # "what would make it say melanoma?"
over = gradcam.overlay(r["rgb"], r["heatmap"])
gradcam.border_attention(r["heatmap"])        # share of attention outside the centre
gradcam.uniform_border_share()                # reference value: 0.80
```

- `person2_experiments.load_recipe()` returns the B3 recipe as a config dict (`configs/B3_final.yaml`). The demo must build the model with `models.build_model(recipe["model_name"], pretrained=False)`.
- `models.verify_dropout_head(model)` raises an error if a model does not end in `Dropout → Linear(…,7)`.
- **Normalisation: ImageNet mean/std** for all B2/B3 models (`data.IMAGENET_MEAN/STD`). `gradcam.preprocess` already does this, so the demo can pass raw images.
- Logits of every run: `results/<run>/val_logits.npy` with `labels.npy`; same order as `data.load_split(root, "val")`.

## 4. Things you must know

1. **The validation set is tiny** (193 images: 1 df, 3 vasc, 8 akiec). I never ranked configurations by one seed. Your temperature and thresholds rest on the same 193 images, so say this in §8.
2. **Logit-adjusted loss shifts the class prior.** If B3 uses it, the raw logits are balanced across classes but the validation set is still ~2/3 nevus. Temperature scaling (one scalar) cannot repair that, so check ECE/NLL carefully before and after, and report it instead of hiding it.
3. **Ensemble diversity is limited:** the five B3 members share the same pretrained backbone and differ only in head initialisation, data order and augmentation. Expect less diversity than five models from scratch; MC dropout vs ensemble may therefore be closer than the literature suggests. Report whichever you find.
4. **Frozen BatchNorm:** B2a keeps the backbone in eval mode during training (so BN statistics don't drift). B2b/B3 train BN normally. `enable_mc_dropout` leaves BN in eval mode in both cases, which is what you want.
5. **Early stopping and best epoch:** checkpoints are the epoch with the best validation macro-F1 (patience 6 for B2b/B3). That choice also used the validation set, so validation numbers of B2b/B3 are slightly optimistic. State this when you compare val vs test.
6. **Parameter counts** in `results`/configs: `n_parameters` = trainable, `n_parameters_total` = all.
7. **Do not re-run training in the working copy** to "check": use `person2_experiments.is_done(...)`; its runner skips finished runs.
8. **I could not see** `evaluate.py` and `utils.py` when writing my code (they were not in my upload). `train.py` only uses the functions Person 1 already called, plus an explicit `model.eval()` before predictions. If you find a mismatch, tell me.

## 5. What didn't work / was not obvious (for the report)

**[FILL]** — write down every failed or surprising run (e.g., a loss that over-predicts rare classes, a learning rate that diverged, unstable val macro-F1, Kaggle time-outs). Negative results are valuable in this course.

## 6. Open

- The report text assumes these LaTeX labels exist: `sec:baseline`, `sec:dataset`, `sec:approach2`, `sec:errors`. Rename in Overleaf if yours differ.
- Add `report/references_person2.bib` to Overleaf, and check every entry against its publisher page before submission.
- Overleaf link, course code (CS-423 vs CS320) and the `young2021stress` authors are still Person 1's open items.
- Deadline: confirm Week 14 vs Week 15 with the instructor.
