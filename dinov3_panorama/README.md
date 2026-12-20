# DINOv3 slice-level PDAC detection on PANORAMA

**DINOv3 ViT-B/16** (`timm/vit_base_patch16_dinov3.lvd1689m`), fine-tuned with parameter-efficient methods on
**pancreas-ROI axial CT slices** from the PANORAMA dataset and evaluated as a **scan-level PDAC vs non-PDAC classifier**
on a patient-disjoint held-out test split of 331 contrast-enhanced CT studies (100 PDAC, 231 non-PDAC).

**Headline:** **E7_ls_2d** (all LayerNorms + LoRA r=4 on blocks 10–11 + head dropout 0.3 + label smoothing 0.05;
76k trainable parameters) reaches a **test scan ROC-AUC of 0.917 [95% CI 0.881–0.948]**. Its pooling rule (GeMPool,
p=3) was chosen on validation. On the 71 manual-mask PDAC test scans it ranks lesion slices above non-lesion slices
of the same scan with a **within-scan slice AUC of 0.751**. Its top-1 slice contains the lesion in 58% of these scans.

![Slice walkthrough](figures/slice_walkthrough.png)

*Every pancreas-ROI slice of one held-out test PDAC study (100608_00001, Philips, 31 × 3 mm slices), exactly as the
model sees it. The red contour is the radiologist's PDAC mask and the frame colour is the slice label; the title
gives the E7_ls_2d slice probability (★ = top-3). This is a **best-case** example: within-scan slice AUC 0.98, against
a mean of 0.75 over the 71 manual-mask test scans. In this scan the non-lesion slices also score high (0.6–0.9);
see the shortcut audit below.*

![Side view of the ROI slicing](figures/slice_side_view.png)

*The same study from the side (sagittal) and front (coronal), rebuilt from the cached ROI stack through the lesion
centroid at true proportions (110 mm window). All panels share one vertical axis: each dashed band is one 3 mm axial
slice and lines up with the E7_ls_2d probability p(z) on the right. The shaded red band is the ground-truth lesion
span; the dashed yellow line is the validation Youden threshold for the scan score.*

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | [`scripts/make_split.py`](scripts/make_split.py) | **Patient-level split** (seed 42, whole patients only, zero overlap; 2,238 studies / 2,224 patients). Test and val each hold 331 studies (71 manual-mask PDAC + 29 automatic-mask PDAC + 231 non-PDAC); train holds the remaining 1,576. |
| 2 | [`scripts/prepare_panorama.py`](scripts/prepare_panorama.py) | Streams CTs from the NAS zips, reorients to RAS and stores slices in radiological view. The ROI comes **only from the TotalSegmentator pancreas mask** (class 7), never from ground truth: a square x-y box around the pancreas bbox **+ 40% margin per side** (≥ 180 mm), z = pancreas range ± 2 slices. If the pancreas is missing, a central box is used instead (7 studies). Window [-125, 225] HU, 256×256, uint8 cache. **No left-right flips**, in preprocessing or in augmentation, because pancreas anatomy is asymmetric. |
| — | | **Slice labels:** non-PDAC → 0. **Manual-mask** PDAC: lesion ≥ 25 px → 1, 0 px → 0, 1–24 px → excluded. **Automatic-mask** PDAC → excluded from slice training (the AI masks are not trusted), but still scored at scan level. Result: 2,237 studies, 133,260 slices (7,127 positive, 115,225 negative, 10,908 excluded). |
| E0 | [`scripts/run_e0.py`](scripts/run_e0.py) | Frozen DINOv3 embeddings + `StandardScaler` + `LogisticRegression(class_weight="balanced")`. |
| E3 / E7_ls | [`scripts/train_peft.py`](scripts/train_peft.py) | E3: all LayerNorms + linear head. E7_ls: E3 + LoRA r=4 (attn.qkv/proj, blocks 10–11) + dropout 0.3 + label smoothing 0.05. Weighted BCE; each epoch uses all positives + 3× resampled negatives; bf16, AdamW, cosine LR; early stopping on val slice AUC; light CT-safe augmentation (affine ±10°, brightness/contrast). |
| 2D vs 2.5D | | 2D = the same slice in all 3 channels; 2.5D = slices [k-1, k, k+1]. E7_ls uses whichever mode won on **E3 val slice AUC** ([`results/mode_decision.json`](results/mode_decision.json)). |
| Eval | [`scripts/eval_test.py`](scripts/eval_test.py) | Everything is chosen on **val only** and then frozen: the scan pooling rule (Max / Top-k / MeanPool / GeMPool) and the binary thresholds. On test: scan AUC with 5,000-resample **patient-level** bootstrap 95% CIs; localization on manual-mask PDAC; shortcut audit. |
| Figures | [`scripts/make_visuals.py`](scripts/make_visuals.py) | Draws the two figures above (same visual style as `dinov3_mosmed/figures/`). |

Full chain: [`run_overnight.sh`](run_overnight.sh) (about 5.3 h end to end; the 4.8 h NAS read is the bottleneck). One study,
`100189_00001` (train, non-PDAC), has a corrupt deflate stream in `batch_1.zip` and is skipped
([`splits/unreadable_studies.csv`](splits/unreadable_studies.csv)).

**ROI coverage caveat:** the TotalSegmentator pancreas ROI contains 62.5% of all manual-PDAC lesion voxels (pooled).
The per-study median is 100%, but 38 of 479 manual-PDAC studies have < 95% of their lesion inside the ROI. Large
tumours that extend beyond the segmented pancreas are therefore partly cropped out.

## 2D vs 2.5D decision

| E3 val slice AUC | 2D | 2.5D | Winner |
|---|---|---|---|
| ([`mode_decision.json`](results/mode_decision.json); the test set is never used) | **0.837** | 0.833 | **2D** → E7_ls_2d |

The two modes are within noise on validation and on test (E3 test scan AUC 0.888 vs 0.878; the CIs overlap).

## Test results (331 studies, 100 PDAC / 231 non-PDAC)

All numbers are from [`results/panorama_summary.json`](results/panorama_summary.json).

### Scan ROC-AUC [95% CI] for every pooling rule

Bold = rule chosen on validation (primary result for that model).

| Model | Trainable | Val slice AUC | Val-chosen rule | Max | Top-2 | Top-3 | Top-5 | MeanPool | GeMPool |
|---|---|---|---|---|---|---|---|---|---|
| E0_2d | 769 | 0.793 | MeanPool | 0.844 [0.798–0.887] | 0.852 [0.807–0.893] | 0.859 [0.815–0.899] | 0.866 [0.823–0.906] | **0.869 [0.826–0.910]** | 0.870 [0.828–0.910] |
| E0_25d | 769 | 0.782 | GeMPool | 0.851 [0.805–0.893] | 0.857 [0.813–0.897] | 0.864 [0.820–0.904] | 0.873 [0.831–0.911] | 0.878 [0.836–0.916] | **0.872 [0.830–0.911]** |
| E3_2d | 39,169 | 0.837 | MeanPool | 0.878 [0.839–0.913] | 0.885 [0.846–0.919] | 0.885 [0.846–0.920] | 0.887 [0.849–0.922] | **0.888 [0.849–0.923]** | 0.886 [0.846–0.921] |
| E3_25d | 39,169 | 0.833 | MeanPool | 0.874 [0.832–0.912] | 0.876 [0.835–0.914] | 0.877 [0.835–0.914] | 0.878 [0.836–0.914] | **0.878 [0.837–0.915]** | 0.874 [0.833–0.912] |
| E7_ls_2d | 76,033 | 0.863 | GeMPool | 0.913 [0.876–0.945] | 0.916 [0.880–0.947] | 0.917 [0.881–0.948] | 0.918 [0.882–0.948] | 0.912 [0.874–0.944] | **0.917 [0.881–0.948]** |

### Binary metrics at thresholds fixed on validation (chosen rule)

| Model | Threshold | Sens | Spec | Bal. acc | F1 | TP / FP / TN / FN |
|---|---|---|---|---|---|---|
| E0_2d | Youden 0.354 | 0.780 | 0.792 | 0.786 | 0.690 | 78 / 48 / 183 / 22 |
| E0_2d | ≥90% sens (val) 0.149 | 0.960 | 0.472 | 0.716 | 0.604 | 96 / 122 / 109 / 4 |
| E0_25d | Youden 0.492 | 0.830 | 0.766 | 0.798 | 0.700 | 83 / 54 / 177 / 17 |
| E0_25d | ≥90% sens (val) 0.349 | 0.930 | 0.571 | 0.751 | 0.637 | 93 / 99 / 132 / 7 |
| E3_2d | Youden 0.343 | 0.790 | 0.827 | 0.808 | 0.721 | 79 / 40 / 191 / 21 |
| E3_2d | ≥90% sens (val) 0.166 | 0.930 | 0.632 | 0.781 | 0.669 | 93 / 85 / 146 / 7 |
| E3_25d | Youden 0.436 | 0.770 | 0.805 | 0.788 | 0.694 | 77 / 45 / 186 / 23 |
| E3_25d | ≥90% sens (val) 0.222 | 0.940 | 0.602 | 0.771 | 0.657 | 94 / 92 / 139 / 6 |
| E7_ls_2d | Youden 0.482 | 0.870 | 0.840 | 0.855 | 0.777 | 87 / 37 / 194 / 13 |
| E7_ls_2d | ≥90% sens (val) 0.344 | 0.950 | 0.667 | 0.808 | 0.699 | 95 / 77 / 154 / 5 |

### Localization: manual-mask PDAC test scans (n = 71)

Within-scan slice AUC = lesion slices (label 1) vs lesion-free slices (label 0) of the same scan, averaged over
scans. P@K = fraction of the K highest-scoring slices that contain lesion. 95% CIs come from a study-level bootstrap.

| Model | Within-scan slice AUC | P@1 | P@3 | P@5 |
|---|---|---|---|---|
| E0_2d | 0.587 [0.536–0.635] | 0.338 [0.225–0.451] | 0.347 [0.268–0.432] | 0.363 [0.290–0.439] |
| E0_25d | 0.595 [0.537–0.650] | 0.408 [0.296–0.521] | 0.376 [0.286–0.469] | 0.361 [0.279–0.448] |
| E3_2d | 0.631 [0.583–0.677] | 0.380 [0.268–0.493] | 0.376 [0.286–0.469] | 0.375 [0.293–0.456] |
| E3_25d | 0.622 [0.571–0.670] | 0.408 [0.296–0.521] | 0.366 [0.277–0.455] | 0.377 [0.299–0.459] |
| E7_ls_2d | 0.751 [0.711–0.790] | 0.577 [0.465–0.690] | 0.516 [0.427–0.606] | 0.501 [0.423–0.580] |

### Shortcut audit

* **Same-patient vs non-PDAC negatives** (slice AUC; 1,092 positive slices vs 3,401 lesion-free slices from the
  same manual-PDAC patients, or vs 13,651 slices from non-PDAC patients). A large gap means much of the signal comes
  from differences between patients, not from the lesion itself.
* **Within-scanner scan AUC** for the three manufacturers with ≥ 5 studies per class. *Macro mean* is the plain
  average of the three; *n-weighted* weights each by its number of test studies (Philips 45, Siemens 137, Toshiba
  103).

| Model | Pos vs same-patient neg | Pos vs non-PDAC neg | Gap | Philips | Siemens | Toshiba | Macro mean | n-weighted |
|---|---|---|---|---|---|---|---|---|
| E0_2d | 0.619 | 0.838 | 0.219 | 0.686 | 0.832 | 0.844 | 0.787 | 0.813 |
| E0_25d | 0.640 | 0.851 | 0.211 | 0.686 | 0.840 | 0.884 | 0.803 | 0.831 |
| E3_2d | 0.656 | 0.881 | 0.225 | 0.760 | 0.850 | 0.883 | 0.831 | 0.847 |
| E3_25d | 0.649 | 0.884 | 0.236 | 0.746 | 0.837 | 0.871 | 0.818 | 0.835 |
| E7_ls_2d | 0.735 | 0.912 | 0.177 | 0.694 | 0.915 | 0.912 | 0.840 | 0.879 |

Test studies per scanner:

| Scanner | Canon Medical Systems | GE MEDICAL SYSTEMS | Philips | SIEMENS | TOSHIBA | unknown |
|---|---|---|---|---|---|---|
| PDAC / non-PDAC | 1 / 0 | 8 / 3 | 35 / 10 | 24 / 113 | 24 / 79 | 8 / 26 |

**Reading the audit.** E7_ls improves lesion-level discrimination the most: the same-patient AUC rises from 0.66 to
0.74, the gap shrinks from 0.23 to 0.18, and localization AUC rises from 0.63 to 0.75. Even so, a large share of the
scan-level signal is still not lesion-specific. The example scan above shows this: its lesion-free slices score
0.6–0.9. The scanner mix is also strongly unbalanced by class (Philips 35 PDAC vs 10 non-PDAC; Siemens 24 vs 113),
and Philips is the weakest scanner for every model. A scanner shortcut is therefore possible, so the
within-scanner numbers should be reported next to the pooled 0.917.

## Layout

```
dinov3_panorama/
├── README.md
├── run_overnight.sh          # full chain
├── scripts/                  # common.py, make_split.py, prepare_panorama.py, run_e0.py, train_peft.py, eval_test.py, make_visuals.py
├── splits/                   # patient split, study + slice tables, unreadable studies
├── results/                  # mode_decision.json, panorama_summary.json, train_*.json, test_scan_preds.csv, slice_preds/*.csv
└── figures/                  # slice_walkthrough.png, slice_side_view.png
```

Not in git (see [`.gitignore`](.gitignore)): `cache_slices/` (8.2 GB), `cache_meta/`, `checkpoints/`, `features_*.npz`,
logs. These are all regenerated by `run_overnight.sh`.
