# Multi-label / multi-class linear probes: SPECTRE vs CT-FM vs TAP-CT (Logistic Regression)

Frozen encoders, saved embeddings (no new inference). All values are 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds** (ddof=0); bold = best model per column.
Probe: `StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)`, seed 42 (same as the binary benchmark).

## 1. RSNA_CSF — cervical vertebrae C1–C7 (multi-label)

n = 2019; positives per vertebra: C1 146, C2 285, C3 73, C4 108, C5 162, C6 277, C7 393. One independent binary probe per vertebra; folds are the exact binary RSNA_CSF folds (stratified on `patient_overall`, grouped by `StudyInstanceUID`); every test fold has positives for all 7 vertebrae. Macro = unweighted mean over C1–C7 within each fold.

| Model | Macro ROC-AUC (C1–C7) | Macro-F1 (C1–C7) |
|---|---|---|
| SPECTRE | **0.583 ± 0.012** | **0.204 ± 0.013** |
| CT-FM | 0.564 ± 0.021 | 0.188 ± 0.008 |
| TAP-CT | 0.575 ± 0.013 | 0.154 ± 0.010 |

### Per-vertebra ROC-AUC (LogReg)

| Model | C1 | C2 | C3 | C4 | C5 | C6 | C7 |
|---|---|---|---|---|---|---|---|
| SPECTRE | 0.609 ± 0.049 | 0.671 ± 0.022 | 0.465 ± 0.027 | 0.508 ± 0.040 | **0.586 ± 0.039** | **0.619 ± 0.028** | **0.621 ± 0.018** |
| CT-FM | **0.628 ± 0.018** | **0.685 ± 0.018** | 0.495 ± 0.098 | 0.502 ± 0.039 | 0.496 ± 0.033 | 0.578 ± 0.030 | 0.565 ± 0.027 |
| TAP-CT | 0.602 ± 0.052 | 0.632 ± 0.020 | **0.591 ± 0.072** | **0.528 ± 0.034** | 0.569 ± 0.040 | 0.550 ± 0.014 | 0.556 ± 0.036 |

## 2. PI-CAI — `case_ISUP` grading (MRI T2W)

### Primary: 4-class ISUP (0 / 1 / 2 / 3+), n = 1500, classes {'0': 847, '1': 228, '2': 234, '3+': 191}

| Model | Acc | Macro-F1 | OvR Macro ROC-AUC | QWK |
|---|---|---|---|---|
| SPECTRE | 0.365 ± 0.028 | 0.280 ± 0.025 | 0.539 ± 0.022 | 0.147 ± 0.043 |
| CT-FM | 0.368 ± 0.018 | 0.287 ± 0.014 | 0.545 ± 0.009 | 0.126 ± 0.056 |
| TAP-CT | **0.397 ± 0.032** | **0.288 ± 0.033** | **0.564 ± 0.026** | **0.154 ± 0.057** |

### Secondary: 6-class ISUP (0–5), n = 1500, classes {'0': 847, '1': 228, '2': 234, '3': 99, '4': 40, '5': 52}

| Model | Acc | Macro-F1 | OvR Macro ROC-AUC | QWK |
|---|---|---|---|---|
| SPECTRE | 0.302 ± 0.028 | 0.179 ± 0.022 | 0.539 ± 0.029 | 0.090 ± 0.053 |
| CT-FM | 0.344 ± 0.028 | **0.200 ± 0.028** | 0.532 ± 0.035 | **0.100 ± 0.069** |
| TAP-CT | **0.384 ± 0.028** | 0.185 ± 0.014 | **0.548 ± 0.014** | 0.067 ± 0.056 |

## Notes

- PI-CAI folds: StratifiedGroupKFold(5, shuffle, seed 42) stratified on the task's grade and grouped by `patient_id` (so they differ from the binary csPCa folds); every test fold contains every class.
- OvR macro ROC-AUC = mean over classes of AUC(y == k, p_k), with p = `predict_proba` of the multinomial Logistic Regression. QWK = Cohen's kappa with quadratic weights on the predicted grade.
- Chance level: ROC-AUC 0.5, QWK 0. Accuracy is not comparable to chance under balanced class weights.
- No `ConvergenceWarning`s were raised (counts per model are stored in the JSON files as `convergence_warnings`).
- Files: `rsna_csf_multilabel.json`, `picai_isup4.json`, `picai_isup6.json`; code: `src/model_benchmark/eval_multiclass.py`.
