# SPECTRE linear probe — RSNA_CSF

Task: binary: any cervical fracture (patient_overall)  
n = 2019 {'no_fracture': 1058, 'fracture': 961}, 5-fold StratifiedGroupKFold(patient) x1  
Preprocessing: `spectre_LP_hu-1000_1000_ras_spacing(0.5, 0.5, 1.0)_roi(512, 512, 256)_crop(128, 128, 64)_cls`

| Model | Split | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| LogReg | fold | 0.635 ± 0.007 | 0.634 ± 0.007 | 0.668 ± 0.010 |
| LogReg | pooled | 0.635 ± 0.000 | 0.635 ± 0.000 | 0.669 ± 0.000 |
| LinearSVM | fold | 0.647 ± 0.008 | 0.646 ± 0.008 | 0.683 ± 0.012 |
| LinearSVM | pooled | 0.647 ± 0.000 | 0.647 ± 0.000 | 0.683 ± 0.000 |
