# SPECTRE linear probe — PI-CAI

Task: binary: csPCa (case_csPCa YES/NO)  
n = 1500 {'no_csPCa': 1075, 'csPCa': 425}, 5-fold StratifiedGroupKFold(patient) x1  
Preprocessing: `spectre_LP_mri_pct0.5_99.5_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`

| Model | Split | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| LogReg | fold | 0.611 ± 0.013 | 0.562 ± 0.026 | 0.590 ± 0.042 |
| LogReg | pooled | 0.611 ± 0.000 | 0.563 ± 0.000 | 0.590 ± 0.000 |
| LinearSVM | fold | 0.571 ± 0.016 | 0.533 ± 0.023 | 0.571 ± 0.046 |
| LinearSVM | pooled | 0.571 ± 0.000 | 0.534 ± 0.000 | 0.571 ± 0.000 |
