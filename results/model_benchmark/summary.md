# Model benchmark: SPECTRE vs CT-FM vs TAP-CT (binary, Logistic Regression linear probe)

Frozen encoders, one embedding per scan, Logistic Regression linear probe. Values are 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; bold = best model per dataset and column.

| Dataset | Modality | Task | Model | n | LogReg Acc | LogReg Macro-F1 | LogReg ROC-AUC |
|---|---|---|---|---|---|---|---|
| PI-CAI | MRI (prostate T2W) | csPCa vs none | SPECTRE | 1500 | 0.611 ± 0.013 | 0.562 ± 0.026 | 0.590 ± 0.042 |
|  |  |  | CT-FM | 1500 | 0.605 ± 0.022 | 0.552 ± 0.018 | 0.579 ± 0.033 |
|  |  |  | TAP-CT | 1500 | **0.636 ± 0.017** | **0.564 ± 0.010** | **0.613 ± 0.013** |
| RSNA_CSF | CT (cervical spine) | any fracture vs none | SPECTRE | 2019 | **0.635 ± 0.007** | **0.634 ± 0.007** | **0.668 ± 0.010** |
|  |  |  | CT-FM | 2019 | 0.581 ± 0.012 | 0.581 ± 0.012 | 0.627 ± 0.022 |
|  |  |  | TAP-CT | 2019 | 0.616 ± 0.013 | 0.615 ± 0.013 | 0.648 ± 0.019 |
| PANORAMA | CT (abdomen) | PDAC vs non-PDAC | SPECTRE | 2237 | **0.818 ± 0.028** | **0.793 ± 0.031** | **0.883 ± 0.016** |
|  |  |  | CT-FM | 2237 | 0.782 ± 0.019 | 0.754 ± 0.023 | 0.855 ± 0.024 |
|  |  |  | TAP-CT | 2237 | 0.742 ± 0.016 | 0.699 ± 0.016 | 0.770 ± 0.014 |
| RSNA_PED | CT (chest, CTPA) | PE present vs absent | SPECTRE | 7122 | **0.784 ± 0.013** | **0.752 ± 0.013** | **0.837 ± 0.016** |
|  |  |  | CT-FM | 7122 | 0.606 ± 0.010 | 0.581 ± 0.010 | 0.636 ± 0.013 |
|  |  |  | TAP-CT | 7122 | 0.615 ± 0.009 | 0.585 ± 0.008 | 0.631 ± 0.005 |

## LogReg ROC-AUC per dataset

| Dataset | SPECTRE | CT-FM | TAP-CT | Winner |
|---|---|---|---|---|
| PI-CAI | 0.590 | 0.579 | 0.613 | TAP-CT |
| RSNA_CSF | 0.668 | 0.627 | 0.648 | SPECTRE |
| PANORAMA | 0.883 | 0.855 | 0.770 | SPECTRE |
| RSNA_PED | 0.837 | 0.636 | 0.631 | SPECTRE |

## Methodology

- **SPECTRE** (`cclaess/SPECTRE`): 1080-d feature-combiner CLS; HU [-1000, 1000] -> [0, 1], RAS, 0.5×0.5×1.0 mm, 512×512×256 ROI, 4×4×4 grid of 128×128×64 crops, bf16. Results reused unchanged from `results/spectre_benchmark/`.
- **CT-FM** (`project-lighter/ct_fm_feature_extractor`): 512-d global-average-pooled last feature map; SPL, 3×1×1 mm, foreground crop, HU [-1024, 2048] -> [0, 1], pad to ×16, fp16 autocast (defaults of `src/extract_ct_fm.py`).
- **TAP-CT** (`fomofo/tap-ct-b-3d@7694ac2`): 768-d CLS from one whole-volume forward pass; LPS, in-plane resize 224×224, z-pad ×4, HU clip [-1008, 822], z-score, fp32 with SDPA attention (defaults of `src/extract_tap_ct.py`).
- **PI-CAI is MRI (T2W).** For every model, HU windowing is replaced by per-volume 0.5–99.5 percentile scaling mapped to the model's input range ([0, 1] for SPECTRE/CT-FM, the [-1008, 822] window before z-scoring for TAP-CT). All three models were pretrained on CT, so PI-CAI is out of domain for all.
- **RSNA_PED** (7,122 CTPA studies; the 157 indeterminate studies are excluded): PE present (`negative_exam_for_pe=0`) vs absent. There is no patient ID, so the CV group is `StudyInstanceUID`. CT-FM and TAP-CT were extracted in one overnight pass (`run_rsna_ped_overnight.sh`, 0 failed scans) and share SPECTRE's exact case order, labels and groups, so all three models use identical folds.
- **Probe:** `StandardScaler` inside the pipeline + `LogisticRegression` (C=1.0, `class_weight="balanced"`, max_iter=5000); same case order and seed as SPECTRE, so folds are identical when the case sets match. Pooled out-of-fold rows are omitted.
- Per-dataset details: `<dataset>/comparison.md`, `<dataset>/{ct_fm,tap_ct}_eval.json`.
