**Language:** English | [עברית](README.he.md)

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

## Pipeline overview

In plain language, this is what happens to one abdominal CT:

1. **Find the pancreas.** TotalSegmentator outlines the pancreas automatically. Nobody marks the tumour.
2. **Crop around the pancreas.** One square box, the same for every slice of the scan, is cut around the whole pancreas
   with a wide margin. Only slices at the height of the pancreas are kept, plus two on each side.
3. **Score every 2D slice.** Each slice becomes a 256×256 image, and the fine-tuned DINOv3 model gives it a probability
   of containing a PDAC lesion.
4. **Localize.** The highest-scoring slices show *where* along the scan the model sees a lesion. On test scans with a
   manual radiologist mask we check whether these really are lesion slices.
5. **Decide for the whole scan.** All slice probabilities are combined into one scan score. For E7_ls_2d this is
   GeMPool, an average that gives high-scoring slices more weight.

```
3D CT → TotalSegmentator pancreas mask → pancreas box crop → 2D slices → DINOv3 + PEFT → p(slice) → GeMPool → scan score
```

Lesion masks are used only to label training slices and to measure localization. They are never a model input, and they
are not needed to score a new scan.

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

## Detailed technical walkthrough

**1. Organ ROI crop: [`prepare_panorama.py`](scripts/prepare_panorama.py).** The TotalSegmentator (`--ml --fast`) pancreas
mask, class 7, defines the region of interest. **The crop is around the organ, never around the lesion.** The PANORAMA
lesion mask is read only to count lesion pixels in the finished crop, for labels and coverage statistics.
- The square x-y side is the longer side of the pancreas box plus a 40% margin on each side, and at least 180 mm. Areas
  outside the image are filled with -125 HU.
- The z-range is the pancreas range ± 2 slices.
- HU values are clipped to [-125, 225] and scaled to [0, 1].
- If the pancreas mask is missing or under 100 voxels, a central box is used: 7 studies (6 train, 1 test).

**2. 2D slice preprocessing.** Slices are put in radiological view, resized to 256×256 (bilinear) and stored as uint8. At
load time they become 3 channels (2D or 2.5D) and are normalised with the ImageNet mean and std. Training batches also get
rotation up to ±10°, translation up to 5%, and brightness/contrast jitter of 0.1.

**3. Baseline: [`run_e0.py`](scripts/run_e0.py).** Frozen DINOv3 features (768-d) → `StandardScaler` → balanced logistic
regression, fitted on train slices only.

**4. PEFT model: [`train_peft.py`](scripts/train_peft.py), with the network in [`common.py`](scripts/common.py).**

| Component | E7_ls setting |
|---|---|
| Backbone | DINOv3 ViT-B/16, all original weights frozen except the LayerNorms |
| LayerNorm | all LayerNorms trainable (38,400 parameters) |
| LoRA | r = 4, alpha = 8, dropout 0.1, on `attn.qkv` and `attn.proj` of blocks 10–11 (36,864 parameters) |
| Head | Dropout 0.3 + `nn.Linear(768, 1)` (769 parameters) |
| Sampling | each epoch: all 4,866 positive train slices + 14,598 randomly drawn negatives (1:3) |
| Loss | BCE with label smoothing 0.05 (targets 0.05 / 0.95) and `pos_weight` = 3.0 (sampled negatives / positives) |
| Optimizer | AdamW, LR 1e-3 (head) and 1e-4 (LayerNorm, LoRA), weight decay 0.01 |
| Schedule | cosine with 1 warmup epoch, up to 20 epochs, batch 64, bf16; early stopping on val slice AUC (patience 5). E7_ls_2d: best epoch 11 of 16 run |

**5. Localization metrics: [`eval_test.py`](scripts/eval_test.py).** Computed on the 71 manual-mask PDAC test scans, one scan
at a time:
- **Within-scan Localization AUC:** ROC-AUC of lesion slices (≥ 25 px) against lesion-free slices *of the same scan*,
  averaged over scans. E7_ls_2d: **0.751**.
- **P@1:** the share of scans whose single highest-scoring slice contains any lesion pixel. E7_ls_2d: **0.577**. A
  randomly chosen slice would score 0.259 on average.

**6. Scan-level inference: [`eval_test.py`](scripts/eval_test.py).** All ROI slices of a scan are pooled into one score.
GeMPool is the generalized mean with p = 3: `(mean(p_slice³))^(1/3)`. One trained model is used, not an ensemble.

## Data splitting and validation protocol

**A single fixed Train/Val/Test split is used. There is no cross-validation.**
- **Why one split:** PANORAMA ships no official split, so [`make_split.py`](scripts/make_split.py) builds one (seed 42). With
  479 manual-mask PDAC studies, val and test can each hold 71 of them and still leave 337 for training.
- **The cost:** results depend on one particular draw of patients. The bootstrap CIs cover the sampling of test patients,
  not a different split or training seed.
- **How:** whole patients are assigned at random until test and val each reach 71 manual-mask PDAC, 29 automatic-mask PDAC
  and 231 non-PDAC studies.

| Split | Patients | Studies | % of 2,238 | PDAC, manual mask | PDAC, automatic mask (weak label) | Non-PDAC |
|---|---|---|---|---|---|---|
| Train | 1,568 | 1,576 | 70.4% | 337 | 139 | 1,100 |
| Val | 330 | 331 | 14.8% | 71 | 29 | 231 |
| Held-out test | 326 | 331 | 14.8% | 71 | 29 | 231 |
| **Total** | **2,224** | **2,238** | **100%** | **479** | **197** | **1,562** |

One non-PDAC train study is unreadable, so 1,575 train studies (2,237 in total) have slices:

| Split | Slices | % of 133,260 | Positive | Negative, manual-mask PDAC | Negative, non-PDAC | Excluded, 1–24 px | Excluded, automatic mask | Labelled (0 or 1) |
|---|---|---|---|---|---|---|---|---|
| Train | 93,763 | 70.4% | 4,866 | 12,951 | 68,110 | 134 | 7,702 | 85,927 |
| Val | 19,794 | 14.9% | 1,169 | 2,643 | 14,469 | 28 | 1,485 | 18,281 |
| Held-out test | 19,703 | 14.8% | 1,092 | 3,401 | 13,651 | 18 | 1,541 | 18,144 |
| **Total** | **133,260** | **100%** | **7,127** | **18,995** | **96,230** | **180** | **10,728** | **122,352** |

Excluded slices are left out of training and slice AUC, but still count in the scan score. Sources:
[`panorama_split.csv`](splits/panorama_split.csv), [`panorama_studies.csv`](splits/panorama_studies.csv) and
[`panorama_slices.csv`](splits/panorama_slices.csv).

**What each split is used for:** train fits the weights. Val selects the best epoch, 2D or 2.5D input, the pooling rule and
the thresholds. Test is used only for the final numbers.

## Data leakage prevention and shortcut checks

| Check | Status | Evidence |
|---|---|---|
| No patient in two splits | Pass | asserted in `make_split.py`; recounted from the split file: 0 of 2,224 patients |
| No duplicate scans across splits | Pass, with a note | one duplicate pair exists, `100205_00001` and `100278_00001` (different patient IDs, identical ROI slices and mask). Both are in train, so val and test are unaffected. No other pair has a similarity above 0.97 |
| Scaling, sampling and `pos_weight` from train only | Pass | `StandardScaler`, negative sampling and `pos_weight` use train slices only |
| Augmentation in training only | Pass | val and test loaders apply none |
| Evaluation mode | Pass | `net.eval()` and `torch.no_grad()` in every prediction path |
| ROI from the organ only | Pass | the box uses only the TotalSegmentator pancreas mask, or a fixed central box |
| Same preprocessing for all splits | Pass | one function processes every study, and all 2,237 metadata files carry the same ROI version |
| Epoch, input mode, pooling and thresholds chosen on val | Pass | `train_peft.py` and `eval_test.py` select on val; E7_ls_2d is also the best model on val |
| Independent folds | Not applicable | single split; each model starts from fresh pretrained weights |

**Shortcut findings.** The model results are in the [shortcut audit](#shortcut-audit) below. Three more points matter when
reading the 0.917:
- **Scanner alone is informative.** Scoring each test scan only by the PDAC rate of its scanner in the train split gives an
  AUC of **0.717**, without looking at the image.
- **Crop size differs by class.** The median ROI side in the test set is 201 mm for PDAC and 228 mm for non-PDAC, and size
  alone gives an AUC of 0.683. Every crop is resized to 256×256, so the model can see this as magnification. Within three
  equal-sized groups of crop size, E7_ls_2d still reaches 0.891, 0.909 and 0.906, so crop size does not explain most of
  its performance.
- **Slice thickness and slice count are weak on test.** Used alone they give AUCs of 0.501 and 0.523.

**Test is higher than val.** With GeMPool, E7_ls_2d reaches a scan AUC of 0.857 on val and 0.917 on test. All selection was
done on val, so this is not test-set tuning. It may reflect an easier test draw, which a single split cannot rule out.

**Not measured:** a mid-pancreas AUC (the counterpart of the mid-lung check in `dinov3_mosmed`), so a slice-position
shortcut has not been tested here.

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
├── README.he.md             # Hebrew version
├── run_overnight.sh          # full chain
├── scripts/                  # common.py, make_split.py, prepare_panorama.py, run_e0.py, train_peft.py, eval_test.py, make_visuals.py
├── splits/                   # patient split, study + slice tables, unreadable studies
├── results/                  # mode_decision.json, panorama_summary.json, train_*.json, test_scan_preds.csv, slice_preds/*.csv
└── figures/                  # slice_walkthrough.png, slice_side_view.png
```

Not in git (see [`.gitignore`](.gitignore)): `cache_slices/` (8.2 GB), `cache_meta/`, `checkpoints/`, `features_*.npz`,
logs. These are all regenerated by `run_overnight.sh`.
