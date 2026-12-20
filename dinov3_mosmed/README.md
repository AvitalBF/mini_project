**Language:** English | [עברית](README.he.md)

# DINOv3 slice-level COVID-19 detection on MosMedData

Fine-tuned **DINOv3 ViT-B/16** (`timm/vit_base_patch16_dinov3.lvd1689m`, ungated) on **2D axial lung slices**, trained
with radiologist lesion masks from 50 CT-1 studies plus 50 healthy CT-0 studies, and tested as a **scan-level
classifier on 1,010 unseen MosMedData studies**.

**Headline:** the pre-declared primary model **E7_ls** (all LayerNorms + LoRA r=4 + label smoothing, scan score =
Top-2 mean of slice probabilities) reaches a **held-out scan ROC-AUC of 0.910 [95% CI 0.890–0.929]** (CT-1..4 vs CT-0,
n = 1,010) with **76k trainable parameters**.

![Slice walkthrough](figures/slice_walkthrough.png)

*One masked CT-1 study: how every axial slice is dropped, labelled or excluded, the E7_ls slice probabilities, and
the Top-2 slices that make up the scan score. This is a best-case example (within-scan slice AUC 1.00; the mean over
the 50 masked CV scans is 0.87).*

![Side view of the axial slicing](figures/slice_side_view.png)

*The same study from the side (sagittal) and front (coronal), cut through the largest 3D lesion at true physical
proportions (0.65 × 0.65 × 8 mm voxels). All three panels share one vertical axis: each dashed band is one 8 mm
axial slice, coloured by category, and lines up with the E7_ls slice probability p(z) on the right.*

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 2–3 | [`scripts/prepare_data.py`](scripts/prepare_data.py) | Patient-level split (seed 42): **100 train/CV studies** (all 50 masked CT-1 + 50 random CT-0) in 5 `StratifiedGroupKFold` folds; **1,010 held-out** studies (204 CT-0, 634 CT-1, 125 CT-2, 45 CT-3, 2 CT-4). Keeps axial slices with TotalSegmentator lung area ≥ 2,500 px (lobes 10–14). Labels: CT-0 → 0; masked study: lesion ≥ 50 px → 1, 0 px → 0, 1–49 px → excluded. Preprocessing: square per-study 3D lung box + 15% margin (padded with air), window [-1350, 150] HU, 256×256 bilinear, uint8 cache. |
| E0 | [`scripts/run_e0.py`](scripts/run_e0.py) | Frozen DINOv3 embeddings + 5-fold `StandardScaler` + `LogisticRegression(class_weight="balanced")`. |
| 4 / 4B | [`scripts/train_peft.py`](scripts/train_peft.py), [`scripts/train_peft_4b.py`](scripts/train_peft_4b.py) | PEFT sweeps on the same 5 folds (bf16, batch 32, AdamW, cosine LR, light CT-safe augmentation, weighted BCE, early stopping on validation slice AUC). Only the trainable weights and head are saved. |
| 5 | [`scripts/eval_heldout.py`](scripts/eval_heldout.py) | Held-out inference with 5-fold ensembles: same preprocessing applied on the fly, one shared backbone with checkpoint weights swapped in per fold, bootstrap CIs (5,000 resamples). |
| — | [`scripts/make_slice_example.py`](scripts/make_slice_example.py), [`scripts/make_side_view.py`](scripts/make_side_view.py) | Draw the two figures above. |

Final slice set (threshold 2,500 px): **3,198 slices**: 750 positive, 1,638 CT-0 negatives, 810 negatives from masked
studies. 25 borderline slices excluded.

## Cross-validation results (5-fold OOF, 100 studies)

Scan AUC = 50 masked CT-1 vs 50 CT-0 studies. Mid-lung = slices in the middle 20–80% of each study's lung z-range
(a check for slice-position shortcuts).

**Step 4: 15 epochs, patience 4**

| Exp | Setup | Trainable | Slice AUC | Mid-lung | Scan Max | Scan Top-2 | Scan Top-3 |
|---|---|---|---|---|---|---|---|
| E0 | frozen features + LogReg | 769 | 0.761 | 0.774 | 0.819 | 0.788 | 0.797 |
| E1 | frozen backbone, linear head | 769 | 0.769 | 0.747 | 0.790 | 0.792 | 0.789 |
| E2 | LN blocks 10–11 + norm | 8,449 | 0.783 | 0.766 | 0.795 | 0.804 | 0.803 |
| E3 | all LayerNorms | 39,169 | 0.852 | 0.856 | 0.879 | 0.881 | 0.880 |
| E4 | LoRA r=1 (qkv, proj; blocks 10–11) + E2 | 17,665 | 0.812 | 0.802 | 0.838 | 0.847 | 0.846 |
| E5 | LoRA r=2 + E2 | 26,881 | 0.835 | 0.824 | 0.868 | 0.872 | 0.867 |
| E6 | LoRA r=4 + E2 | 45,313 | 0.842 | 0.838 | 0.882 | 0.887 | 0.884 |

**Step 4B: 30 epochs, patience 6, 2-epoch warmup.** Train AUC is measured on the training folds at the best epoch.

| Exp | Setup | Trainable | Avg best ep | Train AUC | Slice AUC | Mid-lung | Scan Max | Scan Top-2 | Scan Top-3 |
|---|---|---|---|---|---|---|---|---|---|
| E3_30ep | all LN | 39,169 | 22.2 | 0.958 | 0.875 | 0.884 | 0.898 | 0.906 | 0.905 |
| E6_30ep | LoRA r=4 + LN 10–11 | 45,313 | 23.6 | 0.950 | 0.872 | 0.875 | 0.930 | 0.933 | 0.928 |
| E7_combo | all LN + LoRA r=4 | 76,033 | 23.2 | 0.974 | 0.894 | 0.903 | 0.934 | 0.934 | 0.921 |
| E7_drop_wd | + head dropout 0.3, WD 0.05 | 76,033 | 21.8 | 0.972 | 0.895 | 0.904 | 0.934 | 0.934 | 0.926 |
| E7_l1_enet | + dropout 0.3, L1 on head | 76,033 | 21.6 | 0.972 | 0.897 | 0.905 | 0.939 | 0.938 | 0.928 |
| **E7_ls** | + dropout 0.3, label smoothing 0.05 | 76,033 | 23.8 | 0.975 | **0.908** | **0.915** | **0.942** | **0.947** | **0.938** |
| E7_focal | + dropout 0.3, focal loss (γ = 2) | 76,033 | 23.4 | 0.976 | 0.897 | 0.906 | 0.939 | 0.941 | 0.935 |

## Leakage and shortcut audit

- **Folds are independent.** A fresh pretrained backbone, LoRA layers, head and optimizer are built inside every
  fold. Train and validation share 0 studies in every fold, and no study appears in two folds.
- **The held-out set was not used during development.** No training script reads [`splits/heldout_test_studies.csv`](splits/heldout_test_studies.csv), and
  it shares 0 studies with the train/CV set.
- **Pathology vs patient shortcuts.** E7_ls slice AUC is 0.924 for positives vs CT-0 negatives and **0.874 for
  positives vs negatives from the same masked patients and scanners**. On mid-lung slices it is 0.914, close to the
  overall 0.908, so slice position is not driving the score.
- **Scanner and protocol.** Masked and CT-0 training studies are all 512×512 with 8 mm slices and similar in-plane
  spacing (0.73 vs 0.74 mm). Mean lung HU (−810 vs −829) differs because of the lesions themselves. Slice count
  (41.0 vs 43.5) is a weak scan-level confounder; it would push CT-0 Top-k scores up, i.e. against the model.
- **The two pipelines agree exactly.** Step 5's on-the-fly preprocessing matches the training cache byte for byte,
  and its checkpoint loading reproduces the stored OOF probabilities exactly.
- **Caveat: CV scores are optimistic.** CV early stopping selects the best epoch on the validation fold, so CV
  numbers are biased upward. The held-out test is the unbiased estimate.

## Held-out test results (1,010 studies, 5-fold ensembles)

Positives are CT-1..4 (n = 806), negatives CT-0 (n = 204). 95% CIs from 5,000 bootstrap resamples of studies.

| Model | CV Top-2 | **Test Top-2 [95% CI]** | Test Max | Test Top-3 | Test Top-5 | Test MeanPool |
|---|---|---|---|---|---|---|
| E0 | 0.788 | 0.787 [0.752–0.820] | 0.784 | 0.791 | 0.792 | 0.767 |
| E3_30ep | 0.906 | 0.884 [0.859–0.908] | 0.882 | 0.883 | 0.879 | 0.838 |
| E6_30ep | 0.933 | 0.883 [0.859–0.906] | 0.879 | 0.883 | 0.882 | 0.843 |
| E7_combo | 0.934 | 0.899 [0.877–0.919] | 0.894 | 0.897 | 0.893 | 0.856 |
| **E7_ls (primary)** | 0.947 | **0.910 [0.890–0.929]** | 0.907 | 0.908 | 0.906 | 0.864 |

**E7_ls by severity (Top-2, each class vs CT-0):**

| CT-1 (n = 634) | CT-2 (n = 125) | CT-3 (n = 45) | CT-4 (n = 2) |
|---|---|---|---|
| 0.892 [0.869–0.915] | 0.978 [0.963–0.990] | 0.972 [0.946–0.991] | 0.978 (n too small) |

**E7_ls binary operating point.** The threshold of 0.877 was fixed on CV OOF scan scores before testing. Youden's J
and the 90%-sensitivity rule both select it; on CV it gives sensitivity 0.90 and specificity 0.88. On the held-out
set: **sensitivity 0.828, specificity 0.843, balanced accuracy 0.835, F1 0.886** (TP 667, FP 32, TN 172, FN 139).
Within-scan slice AUC (CV, 50 masked scans): 0.868 ± 0.146.

**Takeaways**
- Tuning normalisation layers and adding low-rank attention adapters beats a frozen backbone by about 0.12 held-out
  AUC.
- Moderate and severe disease (CT-2 and above) is detected almost perfectly. Mild CT-1 is the remaining challenge.
- Top-k pooling beats averaging all slices by about 0.04, because small lesions get diluted in a whole-scan mean.
- The CV-to-test drop (−0.037 for E7_ls) fits the optimistic CV epoch selection. Some calibration shift is also
  expected, since test scores average 5 fold models.

## Reproduce

```bash
cd dinov3_mosmed                                     # all paths resolve from scripts/ via BASE_DIR
export OMP_NUM_THREADS=2
nice -n 10 python scripts/prepare_data.py            # ~20 s, CPU only
nice -n 10 python scripts/run_e0.py                  # E0
nice -n 10 python scripts/train_peft.py --exp all    # E1–E6 (~16 min, RTX 5090)
nice -n 10 python scripts/train_peft_4b.py --exp all # Step 4B (~65 min)
nice -n 10 python scripts/eval_heldout.py            # Step 5 (~10 min)
python scripts/make_slice_example.py                 # figures/slice_walkthrough.png
python scripts/make_side_view.py                     # figures/slice_side_view.png
```

Requirements: `torch`, `timm>=1.0.20` (DINOv3), `peft`, `nibabel`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`,
`Pillow`. Inputs are local and not in git: MosMedData NIfTI studies and masks under
`/workspace/mosmed_full_data/mosmed_data_unzipped/`, and TotalSegmentator `--ml --fast` outputs under
`/workspace/totalseg_outputs/MosMedData/`.

**Not committed** (regenerate with the scripts above; written to the `dinov3_mosmed/` root): `cache_slices/`,
`checkpoints/`, `e0_features.npz`, logs, and the 4.5 MB `step5_e7_ls_slice_preds.csv`.

## Repository layout

| Folder | Contents |
|---|---|
| [`scripts/`](scripts/) | Pipeline scripts (above) |
| [`splits/`](splits/) | [`train_cv_studies.csv`](splits/train_cv_studies.csv) (100 studies + folds), [`train_cv_slices.csv`](splits/train_cv_slices.csv) (3,198 slices), [`heldout_test_studies.csv`](splits/heldout_test_studies.csv) (1,010 studies) |
| [`results/`](results/) | [`peft_results.csv`](results/peft_results.csv) (E1–E6), [`peft_4b_results.csv`](results/peft_4b_results.csv) (Step 4B), [`step5_summary.json`](results/step5_summary.json) (held-out metrics + CIs), [`step5_heldout_scan_preds.csv`](results/step5_heldout_scan_preds.csv) (per-study scores, 5 models) |
| [`results/oof_preds/`](results/oof_preds/) | 14 out-of-fold slice prediction files (`e0`, `E1`–`E6`, Step 4B runs), e.g. [`E7_ls_oof_preds.csv`](results/oof_preds/E7_ls_oof_preds.csv) |
| [`figures/`](figures/) | [`slice_walkthrough.png`](figures/slice_walkthrough.png), [`slice_side_view.png`](figures/slice_side_view.png), [`sanity_grid.png`](figures/sanity_grid.png) (preprocessing check) |

**Data notes:** all 100 CV studies are LAS-oriented. Two held-out CT-1 studies (`study_0551` PLS, `study_0707` RPS)
are reoriented to LAS during evaluation. No held-out study lacked lung slices.
