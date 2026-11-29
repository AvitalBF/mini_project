# PANORAMA: SPECTRE vs CT-FM vs TAP-CT (linear probe)

Task: binary: PDAC vs non-PDAC (clinical_information.xlsx)  
Metrics: 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; best value per column in bold.

| Model | n | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC | LinearSVM Acc | LinearSVM Macro-F1 | LinearSVM ROC-AUC |
|---|---|---|---|---|---|---|---|
| SPECTRE | 2237 | **0.818 ± 0.028** | **0.793 ± 0.031** | **0.883 ± 0.016** | **0.814 ± 0.023** | **0.792 ± 0.025** | **0.885 ± 0.018** |
| CT-FM | 2237 | 0.782 ± 0.019 | 0.754 ± 0.023 | 0.855 ± 0.024 | 0.785 ± 0.019 | 0.760 ± 0.021 | 0.855 ± 0.020 |
| TAP-CT | 2237 | 0.742 ± 0.016 | 0.699 ± 0.016 | 0.770 ± 0.014 | 0.759 ± 0.008 | 0.725 ± 0.007 | 0.803 ± 0.011 |

Preprocessing:
- SPECTRE: `spectre_LP_hu-1000_1000_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`
- CT-FM: `pretrain_spacing(3.0, 1.0, 1.0)`
- TAP-CT: `tapct_card_lps_resize224_padz4_clip-1008_822_zscore_wholevolume_cls`
