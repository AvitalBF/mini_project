# RSNA_CSF: SPECTRE vs CT-FM vs TAP-CT (linear probe)

Task: binary: any cervical fracture (patient_overall)  
Metrics: 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; best value per column in bold.

| Model | n | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC | LinearSVM Acc | LinearSVM Macro-F1 | LinearSVM ROC-AUC |
|---|---|---|---|---|---|---|---|
| SPECTRE | 2019 | **0.635 ± 0.007** | **0.634 ± 0.007** | **0.668 ± 0.010** | **0.647 ± 0.008** | **0.646 ± 0.008** | **0.683 ± 0.012** |
| CT-FM | 2019 | 0.581 ± 0.012 | 0.581 ± 0.012 | 0.627 ± 0.022 | 0.590 ± 0.018 | 0.590 ± 0.018 | 0.632 ± 0.023 |
| TAP-CT | 2019 | 0.616 ± 0.013 | 0.615 ± 0.013 | 0.648 ± 0.019 | 0.622 ± 0.016 | 0.620 ± 0.016 | 0.670 ± 0.024 |

Preprocessing:
- SPECTRE: `spectre_LP_hu-1000_1000_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`
- CT-FM: `pretrain_spacing(3.0, 1.0, 1.0)`
- TAP-CT: `tapct_card_lps_resize224_padz4_clip-1008_822_zscore_wholevolume_cls`
