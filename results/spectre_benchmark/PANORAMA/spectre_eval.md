# SPECTRE linear probe — PANORAMA

Task: binary: PDAC vs non-PDAC (clinical_information.xlsx)  
n = 2237 {'non-PDAC': 1561, 'PDAC': 676}, 5-fold StratifiedGroupKFold(patient) x1  
Preprocessing: `spectre_LP_hu-1000_1000_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`

| Model | Split | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| LogReg | fold | 0.818 ± 0.028 | 0.793 ± 0.031 | 0.883 ± 0.016 |
| LogReg | pooled | 0.818 ± 0.000 | 0.793 ± 0.000 | 0.883 ± 0.000 |
| LinearSVM | fold | 0.814 ± 0.023 | 0.792 ± 0.025 | 0.885 ± 0.018 |
| LinearSVM | pooled | 0.814 ± 0.000 | 0.792 ± 0.000 | 0.886 ± 0.000 |
