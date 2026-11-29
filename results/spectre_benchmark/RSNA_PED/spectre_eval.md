# SPECTRE linear probe — RSNA_PED

Task: binary: PE present (negative_exam_for_pe=0); indeterminate excluded  
n = 7122 {'no_PE': 4911, 'PE': 2211}, 5-fold StratifiedGroupKFold(patient) x1  
Preprocessing: `spectre_LP_hu-1000_1000_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`

| Model | Split | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| LogReg | fold | 0.784 ± 0.013 | 0.752 ± 0.013 | 0.837 ± 0.016 |
| LogReg | pooled | 0.784 ± 0.000 | 0.752 ± 0.000 | 0.837 ± 0.000 |
| LinearSVM | fold | 0.790 ± 0.011 | 0.758 ± 0.012 | 0.841 ± 0.016 |
| LinearSVM | pooled | 0.790 ± 0.000 | 0.758 ± 0.000 | 0.841 ± 0.000 |
