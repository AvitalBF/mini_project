# Model benchmark: SPECTRE vs CT-FM vs TAP-CT (binary linear probe)

Frozen encoders, one embedding per scan, linear probe. Values are 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; bold = best model per dataset and column.

| Dataset | Modality | Task | Model | n | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC | LinearSVM Acc | LinearSVM Macro-F1 | LinearSVM ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| PI-CAI | MRI (prostate T2W) | csPCa vs none | SPECTRE | 1500 | 0.611 ± 0.013 | 0.562 ± 0.026 | 0.590 ± 0.042 | 0.571 ± 0.016 | 0.533 ± 0.023 | 0.571 ± 0.046 |
|  |  |  | CT-FM | 1500 | 0.605 ± 0.022 | 0.552 ± 0.018 | 0.579 ± 0.033 | 0.603 ± 0.040 | 0.555 ± 0.033 | 0.592 ± 0.037 |
|  |  |  | TAP-CT | 1500 | **0.636 ± 0.017** | **0.564 ± 0.010** | **0.613 ± 0.013** | **0.632 ± 0.034** | **0.575 ± 0.024** | **0.621 ± 0.007** |
| RSNA_CSF | CT (cervical spine) | any fracture vs none | SPECTRE | 2019 | **0.635 ± 0.007** | **0.634 ± 0.007** | **0.668 ± 0.010** | **0.647 ± 0.008** | **0.646 ± 0.008** | **0.683 ± 0.012** |
|  |  |  | CT-FM | 2019 | 0.581 ± 0.012 | 0.581 ± 0.012 | 0.627 ± 0.022 | 0.590 ± 0.018 | 0.590 ± 0.018 | 0.632 ± 0.023 |
|  |  |  | TAP-CT | 2019 | 0.616 ± 0.013 | 0.615 ± 0.013 | 0.648 ± 0.019 | 0.622 ± 0.016 | 0.620 ± 0.016 | 0.670 ± 0.024 |
| PANORAMA | CT (abdomen) | PDAC vs non-PDAC | SPECTRE | 2237 | **0.818 ± 0.028** | **0.793 ± 0.031** | **0.883 ± 0.016** | **0.814 ± 0.023** | **0.792 ± 0.025** | **0.885 ± 0.018** |
|  |  |  | CT-FM | 2237 | 0.782 ± 0.019 | 0.754 ± 0.023 | 0.855 ± 0.024 | 0.785 ± 0.019 | 0.760 ± 0.021 | 0.855 ± 0.020 |
|  |  |  | TAP-CT | 2237 | 0.742 ± 0.016 | 0.699 ± 0.016 | 0.770 ± 0.014 | 0.759 ± 0.008 | 0.725 ± 0.007 | 0.803 ± 0.011 |

## Best ROC-AUC per dataset (max over LogReg / LinearSVM)

| Dataset | SPECTRE | CT-FM | TAP-CT | Winner |
|---|---|---|---|---|
| PI-CAI | 0.590 | 0.592 | 0.621 | TAP-CT |
| RSNA_CSF | 0.683 | 0.632 | 0.670 | SPECTRE |
| PANORAMA | 0.885 | 0.855 | 0.803 | SPECTRE |

## Methodology

- **SPECTRE** (`cclaess/SPECTRE`): 1080-d feature-combiner CLS; HU [-1000, 1000] -> [0, 1], RAS, 0.5×0.5×1.0 mm, 512×512×256 ROI, 4×4×4 grid of 128×128×64 crops, bf16. Results reused unchanged from `results/spectre_benchmark/`.
- **CT-FM** (`project-lighter/ct_fm_feature_extractor`): 512-d global-average-pooled last feature map; SPL, 3×1×1 mm, foreground crop, HU [-1024, 2048] -> [0, 1], pad to ×16, fp16 autocast (defaults of `src/extract_ct_fm.py`).
- **TAP-CT** (`fomofo/tap-ct-b-3d@7694ac2`): 768-d CLS from one whole-volume forward pass; LPS, in-plane resize 224×224, z-pad ×4, HU clip [-1008, 822], z-score, fp32 with SDPA attention (defaults of `src/extract_tap_ct.py`).
- **PI-CAI is MRI (T2W).** For every model, HU windowing is replaced by per-volume 0.5–99.5 percentile scaling mapped to the model's input range ([0, 1] for SPECTRE/CT-FM, the [-1008, 822] window before z-scoring for TAP-CT). All three models were pretrained on CT, so PI-CAI is out of domain for all.
- **Probe:** `StandardScaler` inside the pipeline; `LogisticRegression` C=1.0 and `LinearSVC` C=0.01, `class_weight="balanced"`; same case order and seed as SPECTRE, so folds are identical when the case sets match. Pooled out-of-fold rows are omitted.
- Per-dataset details: `<dataset>/comparison.md`, `<dataset>/{ct_fm,tap_ct}_eval.json`.
