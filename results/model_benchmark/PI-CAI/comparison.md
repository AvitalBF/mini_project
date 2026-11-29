# PI-CAI: SPECTRE vs CT-FM vs TAP-CT (linear probe)

Task: binary: csPCa (case_csPCa YES/NO)  
Metrics: 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; best value per column in bold.

| Model | n | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC | LinearSVM Acc | LinearSVM Macro-F1 | LinearSVM ROC-AUC |
|---|---|---|---|---|---|---|---|
| SPECTRE | 1500 | 0.611 ± 0.013 | 0.562 ± 0.026 | 0.590 ± 0.042 | 0.571 ± 0.016 | 0.533 ± 0.023 | 0.571 ± 0.046 |
| CT-FM | 1500 | 0.605 ± 0.022 | 0.552 ± 0.018 | 0.579 ± 0.033 | 0.603 ± 0.040 | 0.555 ± 0.033 | 0.592 ± 0.037 |
| TAP-CT | 1500 | **0.636 ± 0.017** | **0.564 ± 0.010** | **0.613 ± 0.013** | **0.632 ± 0.034** | **0.575 ± 0.024** | **0.621 ± 0.007** |

Preprocessing:
- SPECTRE: `spectre_LP_mri_pct0.5_99.5_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`
- CT-FM: `pretrain_spacing(3.0, 1.0, 1.0)_mri_pct0.5_99.5`
- TAP-CT: `tapct_card_lps_resize224_padz4_clip-1008_822_zscore_wholevolume_cls_mri_pct0.5_99.5`
