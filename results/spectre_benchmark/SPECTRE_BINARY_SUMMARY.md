# SPECTRE Linear Probe: Binary Classification Summary

Frozen SPECTRE-large encoder, 1080-dim CLS embedding, linear probe. Values are 5-fold CV **mean ± std across folds**. Rows are sorted by best ROC-AUC, highest first. **Bold** marks the better probe for each metric.

| Dataset | Modality | Binary Task | n (Class Split) | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC | LinearSVM Acc | LinearSVM Macro-F1 | LinearSVM ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MosMedData | CT (chest) | COVID-19 lung involvement: CT-0 vs CT-1..4 | 1,110 (254 normal / 856 abnormal) | **0.893 ± 0.020** | **0.861 ± 0.023** | 0.946 ± 0.016 | 0.881 ± 0.022 | 0.852 ± 0.024 | **0.949 ± 0.015** |
| PANORAMA | CT (abdomen) | Pancreatic ductal adenocarcinoma (PDAC) vs non-PDAC | 2,237 (1,561 non-PDAC / 676 PDAC) | **0.818 ± 0.028** | **0.793 ± 0.031** | 0.883 ± 0.016 | 0.814 ± 0.023 | 0.792 ± 0.025 | **0.885 ± 0.018** |
| RSNA PE Detection | CT (chest, CTPA) | Pulmonary embolism present vs absent | 7,122 (4,911 no PE / 2,211 PE) | 0.784 ± 0.013 | 0.752 ± 0.013 | 0.837 ± 0.016 | **0.790 ± 0.011** | **0.758 ± 0.012** | **0.841 ± 0.016** |
| RSNA Cervical Spine Fracture | CT (cervical spine) | Any cervical fracture vs none (patient-level) | 2,019 (1,058 no fracture / 961 fracture) | 0.635 ± 0.007 | 0.634 ± 0.007 | 0.668 ± 0.010 | **0.647 ± 0.008** | **0.646 ± 0.008** | **0.683 ± 0.012** |
| PI-CAI | MRI (prostate bpMRI) | Clinically significant prostate cancer (csPCa) vs none | 1,500 (1,075 no csPCa / 425 csPCa) | **0.611 ± 0.013** | **0.562 ± 0.026** | **0.590 ± 0.042** | 0.571 ± 0.016 | 0.533 ± 0.023 | 0.571 ± 0.046 |

## Methodology

- **Encoder:** the same frozen SPECTRE-large model (`cclaess/SPECTRE`) for every dataset: a ViT-L crop encoder plus a feature combiner. The scan embedding is the 1080-dim combiner CLS token. No fine-tuning.
- **Preprocessing:** SPECTRE's official linear-probing pipeline. Volumes are reoriented to RAS, resampled to 0.5×0.5×1.0 mm, center padded or cropped to 512×512×256, and split into a 4×4×4 grid of 128×128×64 crops.
  - **CT** (MosMedData, PANORAMA, RSNA PE, RSNA Cervical Spine): HU clipped to [-1000, 1000] and scaled to [0, 1].
  - **MRI** (PI-CAI): percentile normalization (0.5th–99.5th percentile). SPECTRE was pretrained on CT, so PI-CAI is out of domain.
- **Probe:** `StandardScaler` inside the pipeline, so it is fit on training folds only. Two classifiers, both with `class_weight="balanced"`: `LogisticRegression` (C=1.0) and `LinearSVC` (C=0.01). The SVM's ROC-AUC uses `decision_function` scores.
- **Cross-validation:** 5-fold. For PANORAMA, PI-CAI, RSNA PE and RSNA Cervical Spine, folds come from `StratifiedGroupKFold` grouped by patient, run once. For MosMedData (one scan per study), folds come from `StratifiedKFold`. The existing MosMedData result reported here was run with 5 repeats (mean ± std over 25 folds). A single 5-fold run on the same saved embeddings gives the same numbers within ±0.002 (LogReg AUC 0.944 ± 0.019, LinearSVM AUC 0.948 ± 0.017).
- Pooled out-of-fold metrics are left out of this table. Per-dataset details are in `<dataset>/spectre_eval.{json,md}` and, for MosMedData, in `results/spectre_results.md`.
