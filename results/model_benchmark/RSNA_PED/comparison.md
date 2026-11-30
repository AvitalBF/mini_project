# RSNA_PED: SPECTRE vs CT-FM vs TAP-CT (Logistic Regression linear probe)

Task: binary: PE present (negative_exam_for_pe=0); indeterminate excluded  
Metrics: 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; best value per column in bold.

| Model | n | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC |
|---|---|---|---|---|
| SPECTRE | 7122 | **0.784 ± 0.013** | **0.752 ± 0.013** | **0.837 ± 0.016** |
| CT-FM | 7122 | 0.606 ± 0.010 | 0.581 ± 0.010 | 0.636 ± 0.013 |
| TAP-CT | 7122 | 0.615 ± 0.009 | 0.585 ± 0.008 | 0.631 ± 0.005 |

Preprocessing:
- SPECTRE: `spectre_LP_hu-1000_1000_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`
- CT-FM: `pretrain_spacing(3.0, 1.0, 1.0)`
- TAP-CT: `tapct_card_lps_resize224_padz4_clip-1008_822_zscore_wholevolume_cls`
