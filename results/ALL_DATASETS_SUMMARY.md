# All Datasets Summary: SPECTRE vs CT-FM vs TAP-CT (Logistic Regression linear probe)

Frozen encoders, one embedding per scan, `StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced")`. Every value is a **5-fold cross-validation mean ± std across folds** (no pooled rows, no LinearSVM). **Bold** = best model per dataset/task and column. `n/a` = metric not applicable or not recorded. MosMedData uses a different CV setup from the other datasets; see the Evaluation Notes.

## Table 1 — Binary classification (all datasets)

| Dataset | Modality | Task | Model | n | Acc | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| MosMedData | CT (chest) | COVID-19 lung involvement: CT-0 vs CT-1..4 | SPECTRE | 1,110 | **0.893 ± 0.020** | **0.861 ± 0.023** | **0.946 ± 0.016** |
|  |  |  | CT-FM | 1,110 | 0.710 ± 0.030 | 0.633 ± 0.028 | 0.722 ± 0.031 |
|  |  |  | TAP-CT | 1,110 | 0.723 ± 0.025 | 0.622 ± 0.032 | 0.695 ± 0.040 |
| PANORAMA | CT (abdomen) | PDAC vs non-PDAC | SPECTRE | 2,237 | **0.818 ± 0.028** | **0.793 ± 0.031** | **0.883 ± 0.016** |
|  |  |  | CT-FM | 2,237 | 0.782 ± 0.019 | 0.754 ± 0.023 | 0.855 ± 0.024 |
|  |  |  | TAP-CT | 2,237 | 0.742 ± 0.016 | 0.699 ± 0.016 | 0.770 ± 0.014 |
| RSNA_CSF | CT (cervical spine) | Any cervical fracture vs none | SPECTRE | 2,019 | **0.635 ± 0.007** | **0.634 ± 0.007** | **0.668 ± 0.010** |
|  |  |  | CT-FM | 2,019 | 0.581 ± 0.012 | 0.581 ± 0.012 | 0.627 ± 0.022 |
|  |  |  | TAP-CT | 2,019 | 0.616 ± 0.013 | 0.615 ± 0.013 | 0.648 ± 0.019 |
| RSNA_PED | CT (chest, CTPA) | Pulmonary embolism present vs absent | SPECTRE | 7,122 | **0.784 ± 0.013** | **0.752 ± 0.013** | **0.837 ± 0.016** |
|  |  |  | CT-FM | 7,122 | 0.606 ± 0.010 | 0.581 ± 0.010 | 0.636 ± 0.013 |
|  |  |  | TAP-CT | 7,122 | 0.615 ± 0.009 | 0.585 ± 0.008 | 0.631 ± 0.005 |
| PI-CAI | MRI (prostate T2W) | Clinically significant PCa (csPCa) vs none | SPECTRE | 1,500 | 0.611 ± 0.013 | 0.562 ± 0.026 | 0.590 ± 0.042 |
|  |  |  | CT-FM | 1,500 | 0.605 ± 0.022 | 0.552 ± 0.018 | 0.579 ± 0.033 |
|  |  |  | TAP-CT | 1,500 | **0.636 ± 0.017** | **0.564 ± 0.010** | **0.613 ± 0.013** |

## Table 2 — Multi-class & multi-label classification

Macro ROC-AUC is the one-vs-rest macro average for multi-class tasks and the mean of the 7 per-vertebra AUCs for RSNA_CSF. QWK = quadratic weighted kappa (ordinal agreement).

| Task | n | Model | Acc | Macro-F1 | Macro ROC-AUC | QWK |
|---|---|---|---|---|---|---|
| MosMedData — CT-0..CT-4 severity (5-class) | 1,110 | SPECTRE | **0.655 ± 0.029** | **0.410 ± 0.030** | **0.802 ± 0.037** | n/a |
|  |  | CT-FM | 0.467 ± 0.027 | 0.271 ± 0.023 | 0.595 ± 0.058 | n/a |
|  |  | TAP-CT | 0.519 ± 0.024 | 0.272 ± 0.027 | 0.622 ± 0.039 | n/a |
| MosMedData — CT-0 / 1 / 2 / 3+4 severity (4-class) | 1,110 | SPECTRE | **0.661 ± 0.031** | **0.519 ± 0.045** | **0.820 ± 0.027** | n/a |
|  |  | CT-FM | 0.469 ± 0.024 | 0.346 ± 0.035 | 0.630 ± 0.035 | n/a |
|  |  | TAP-CT | 0.519 ± 0.026 | 0.340 ± 0.032 | 0.613 ± 0.032 | n/a |
| RSNA_CSF — fractured vertebrae C1–C7 (multi-label, 7 binary probes) | 2,019 | SPECTRE | n/a | **0.204 ± 0.013** | **0.583 ± 0.012** | n/a |
|  |  | CT-FM | n/a | 0.188 ± 0.008 | 0.564 ± 0.021 | n/a |
|  |  | TAP-CT | n/a | 0.154 ± 0.010 | 0.575 ± 0.013 | n/a |
| PI-CAI — ISUP grade 0 / 1 / 2 / 3+ (4-class, primary) | 1,500 | SPECTRE | 0.365 ± 0.028 | 0.280 ± 0.025 | 0.539 ± 0.022 | 0.147 ± 0.043 |
|  |  | CT-FM | 0.368 ± 0.018 | 0.287 ± 0.014 | 0.545 ± 0.009 | 0.126 ± 0.056 |
|  |  | TAP-CT | **0.397 ± 0.032** | **0.288 ± 0.033** | **0.564 ± 0.026** | **0.154 ± 0.057** |
| PI-CAI — ISUP grade 0–5 (6-class) | 1,500 | SPECTRE | 0.302 ± 0.028 | 0.179 ± 0.022 | 0.539 ± 0.029 | 0.090 ± 0.053 |
|  |  | CT-FM | 0.344 ± 0.028 | **0.200 ± 0.028** | 0.532 ± 0.035 | **0.100 ± 0.069** |
|  |  | TAP-CT | **0.384 ± 0.028** | 0.185 ± 0.014 | **0.548 ± 0.014** | 0.067 ± 0.056 |

## Table 3 — At-a-glance winners (primary metric)

"Within 1 std" = the margin over the runner-up is smaller than the larger fold std of the two, so the ranking is not reliable.

| Dataset / Task | Primary metric | SPECTRE | CT-FM | TAP-CT | Winner | Margin over 2nd |
|---|---|---|---|---|---|---|
| MosMedData — binary | ROC-AUC | **0.946 ± 0.016** | 0.722 ± 0.031 | 0.695 ± 0.040 | **SPECTRE** | +0.224 |
| MosMedData — CT-0..CT-4 severity (5-class) | OvR Macro ROC-AUC | **0.802 ± 0.037** | 0.595 ± 0.058 | 0.622 ± 0.039 | **SPECTRE** | +0.180 |
| MosMedData — CT-0 / 1 / 2 / 3+4 severity (4-class) | OvR Macro ROC-AUC | **0.820 ± 0.027** | 0.630 ± 0.035 | 0.613 ± 0.032 | **SPECTRE** | +0.190 |
| PANORAMA — binary | ROC-AUC | **0.883 ± 0.016** | 0.855 ± 0.024 | 0.770 ± 0.014 | **SPECTRE** | +0.028 |
| RSNA_CSF — binary | ROC-AUC | **0.668 ± 0.010** | 0.627 ± 0.022 | 0.648 ± 0.019 | **SPECTRE** | +0.021 |
| RSNA_CSF — fractured vertebrae C1–C7 | Macro ROC-AUC | **0.583 ± 0.012** | 0.564 ± 0.021 | 0.575 ± 0.013 | **SPECTRE** | +0.007 (within 1 std) |
| RSNA_PED — binary | ROC-AUC | **0.837 ± 0.016** | 0.636 ± 0.013 | 0.631 ± 0.005 | **SPECTRE** | +0.201 |
| PI-CAI — binary | ROC-AUC | 0.590 ± 0.042 | 0.579 ± 0.033 | **0.613 ± 0.013** | **TAP-CT** | +0.023 (within 1 std) |
| PI-CAI — ISUP grade 0 / 1 / 2 / 3+ (4-class) | OvR Macro ROC-AUC | 0.539 ± 0.022 | 0.545 ± 0.009 | **0.564 ± 0.026** | **TAP-CT** | +0.019 (within 1 std) |
| PI-CAI — ISUP grade 0–5 (6-class) | OvR Macro ROC-AUC | 0.539 ± 0.029 | 0.532 ± 0.035 | **0.548 ± 0.014** | **TAP-CT** | +0.008 (within 1 std) |

Tally: **SPECTRE** wins 7 of 10 head-to-head rows (all MosMedData tasks, PANORAMA, RSNA_CSF binary and C1–C7, RSNA_PED), **TAP-CT** wins the 3 PI-CAI rows (all within 1 std), **CT-FM** wins none. On RSNA_PED, SPECTRE's +0.201 AUC margin is the second largest in the table, after MosMedData binary (+0.224); CT-FM and TAP-CT are tied (AUC 0.636 vs 0.631, within 1 std, while TAP-CT is slightly ahead on Acc and Macro-F1).

## Methodology & Evaluation Notes

- **Encoders (each with its official preprocessing):** SPECTRE-large (`cclaess/SPECTRE`, 1080-d combiner CLS), CT-FM (`project-lighter/ct_fm_feature_extractor`, 512-d average-pooled), TAP-CT (`fomofo/tap-ct-b-3d@7694ac2`, 768-d CLS). The comparison is "model + its own pipeline", not encoders on identical inputs.
- **Probe:** identical for every dataset: `StandardScaler` fit on the training fold only, `LogisticRegression` C=1.0, `class_weight="balanced"`, max_iter=5000, no hyper-parameter tuning.
- **PANORAMA, RSNA_CSF, RSNA_PED, PI-CAI:** `StratifiedGroupKFold` (5 folds, shuffle, seed 42) grouped by patient, run once; mean ± std over 5 folds (ddof=0). All models share identical folds (same case order, labels and groups). RSNA tables have no patient ID, so the group is `StudyInstanceUID`. PANORAMA excludes 1 corrupt scan (2,237 of 2,238); RSNA_PED excludes the 157 indeterminate studies.
- **MosMedData differs:** `StratifiedKFold` (5 folds, no grouping, as there is one scan per study) **repeated 5×** (seeds 42–46), so mean ± std is over **25 folds**. Numbers are copied exactly from `results/model_comparison.md` (`src/evaluate_embeddings.py --repeats 5`). For SPECTRE, a single 5-fold run gives the same binary result within ±0.002 (AUC 0.944 ± 0.019). The MosMed embeddings are not saved in `outputs/`, so **QWK was not computed** for MosMed (`n/a`).
- **MosMed multi-class metrics:** CT-4 has only 2 scans, so most test folds lack it. Macro ROC-AUC averages only the classes present in each fold, while Macro-F1 counts all 5 labels (an absent class scores 0), which depresses 5-class Macro-F1. The 4-class task (CT-3 and CT-4 merged) is the more reliable one.
- **RSNA_CSF C1–C7:** 7 independent binary probes on the exact binary RSNA_CSF folds, and every test fold has positives for all 7 vertebrae. Accuracy is not reported for the multi-label task. Per-vertebra AUCs are in `model_benchmark/multiclass/MULTICLASS_SUMMARY.md`.
- **PI-CAI is MRI (T2W only, no ADC/DWI).** All three encoders were pretrained on CT, and HU windowing was replaced by per-volume 0.5–99.5 percentile scaling, so PI-CAI is out of domain for every model. ISUP folds are stratified on the grade (they differ from the binary csPCa folds), and every class appears in every test fold.
- **RSNA_PED:** CT-FM and TAP-CT were extracted on all 7,122 studies in one overnight pass (`src/model_benchmark/run_rsna_ped_overnight.sh`, 0 failed scans), and their case IDs, labels, groups and order match SPECTRE exactly, so all three models share identical folds.
- **No confidence intervals.** Differences smaller than about one fold std (marked in Table 3) should not be read as a ranking.
- **Sources:** `results/model_comparison.md` (MosMed), `results/model_benchmark/<dataset>/comparison.json` (including RSNA_PED), and `results/model_benchmark/multiclass/*.json`.
