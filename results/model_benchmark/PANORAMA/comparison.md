# PANORAMA: SPECTRE vs CT-FM vs TAP-CT (Logistic Regression linear probe)

Task: binary: PDAC vs non-PDAC (clinical_information.xlsx)  
Metrics: 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; best value per column in bold.

| Model | n | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC |
|---|---|---|---|---|
| SPECTRE | 2237 | **0.818 ± 0.028** | **0.793 ± 0.031** | **0.883 ± 0.016** |
| CT-FM | 2237 | 0.782 ± 0.019 | 0.754 ± 0.023 | 0.855 ± 0.024 |
| TAP-CT | 2237 | 0.742 ± 0.016 | 0.699 ± 0.016 | 0.770 ± 0.014 |

Preprocessing:
- SPECTRE: `spectre_LP_hu-1000_1000_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`
- CT-FM: `pretrain_spacing(3.0, 1.0, 1.0)`
- TAP-CT: `tapct_card_lps_resize224_padz4_clip-1008_822_zscore_wholevolume_cls`
