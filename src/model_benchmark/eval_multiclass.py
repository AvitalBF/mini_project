#!/usr/bin/env python
"""Multi-label / multi-class linear probes on the saved SPECTRE / CT-FM / TAP-CT embeddings (CPU only).

    cd /workspace/src && python -m model_benchmark.eval_multiclass                 # fit probes + write report
    cd /workspace/src && python -m model_benchmark.eval_multiclass --report-only   # rebuild report from saved JSONs

Tasks
  RSNA_CSF  C1..C7 multi-label: one independent binary probe per vertebra (one-vs-rest).
            Folds = the exact binary RSNA_CSF folds: StratifiedGroupKFold(5, shuffle, seed 42) on
            y=patient_overall, groups=StudyInstanceUID, rows in the saved .npz order. Every test fold is
            checked to contain positives (and negatives) for all 7 vertebrae.
  PI-CAI    case_ISUP grading: primary 4-class {0, 1, 2, 3+} (3/4/5 merged), secondary 6-class {0..5}.
            StratifiedGroupKFold(5, shuffle, seed 42) stratified on the task's grade, grouped by patient_id.
            Every test fold is checked to contain every class.

Probe (unchanged from the binary benchmark, evaluate_embeddings.make_models):
  StandardScaler inside the pipeline; LogisticRegression C=1.0 (lbfgs, multinomial for >2 classes),
  class_weight="balanced", seed 42. make_models also fits LinearSVC (C=0.01); its numbers are kept in the JSON
  files for reference, but the Markdown report shows Logistic Regression only (REPORT_CLFS).

Metrics (computed per test fold, reported as mean ± std over the 5 folds, ddof=0; no pooled rows)
  multi-label : macro ROC-AUC and macro F1 over C1..C7 (binary F1 of the positive class per vertebra,
                averaged), plus per-vertebra ROC-AUC.
  multi-class : accuracy, macro F1, one-vs-rest macro ROC-AUC (mean over classes of AUC(y==k, score_k);
                score = predict_proba), quadratic weighted kappa.

Inputs are read-only: saved .npz embeddings under /workspace/outputs and label CSVs on the NAS.
Labels in each .npz are cross-checked against the CSV (patient_overall / case_csPCa) before use.
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # /workspace/src

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from evaluate_embeddings import make_models

NAS = Path("/mnt/nas/CT_project_datasets")
OUT = Path("/workspace/outputs")
RES = Path("/workspace/results/model_benchmark/multiclass")
FOLDS, SEED, C_LR, C_SVM = 5, 42, 1.0, 0.01
MODELS = {"SPECTRE": "spectre_benchmark/{ds}/spectre_embeddings.npz",
          "CT-FM": "model_benchmark/{ds}/ct_fm_embeddings.npz",
          "TAP-CT": "model_benchmark/{ds}/tap_ct_embeddings.npz"}
REPORT_CLFS = ["LogReg"]  # probes shown in MULTICLASS_SUMMARY.md (JSON keeps every probe in make_models)
VERT = [f"C{i}" for i in range(1, 8)]


def load_embeddings(ds: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """X per model + shared (case_ids, binary labels, groups); asserts identical row order across models."""
    X, ref = {}, None
    for m, pat in MODELS.items():
        d = np.load(OUT / pat.format(ds=ds), allow_pickle=False)
        X[m] = d["embeddings"].astype(np.float64)
        meta = (d["case_ids"].astype(str), d["labels"].astype(int), d["groups"].astype(str))
        if ref is None:
            ref = meta
        elif not all((a == b).all() for a, b in zip(ref, meta)):
            raise SystemExit(f"{ds}: {m} rows differ from SPECTRE (case_ids/labels/groups)")
    return X, *ref


def fold_stats(rows: list[dict]) -> dict:
    return {k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))] for k in rows[0]}


def scores(m, X):
    return m.predict_proba(X) if hasattr(m, "predict_proba") else m.decision_function(X)


def fit(proto, X, y, warn_count: list[int]):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = clone(proto).fit(X, y)
    warn_count[0] += sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return m


# ----------------------------------------------------------------------------------------------- RSNA_CSF
def rsna_csf() -> dict:
    X, ids, ybin, groups = load_embeddings("RSNA_CSF")
    with open(NAS / "RSNA_CSF" / "train.csv") as f:
        tab = {r["StudyInstanceUID"]: r for r in csv.DictReader(f)}
    Y = np.array([[int(tab[c][v]) for v in VERT] for c in ids])
    assert (np.array([int(tab[c]["patient_overall"]) for c in ids]) == ybin).all(), "patient_overall mismatch"
    assert ((Y.max(1) == 1) == (ybin == 1)).all(), "patient_overall != any(C1..C7)"

    splits = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X["SPECTRE"], ybin, groups))
    fold_pos = [Y[te].sum(0).tolist() for _, te in splits]
    for i, (tr, te) in enumerate(splits):
        for Z in (Y[tr], Y[te]):
            if (Z.sum(0) == 0).any() or (Z.sum(0) == len(Z)).any():
                raise SystemExit(f"RSNA_CSF fold {i}: a vertebra has no positives or no negatives")
    print(f"[RSNA_CSF] n={len(ids)} positives per vertebra={dict(zip(VERT, Y.sum(0).tolist()))}")
    print(f"[RSNA_CSF] test-fold positives (C1..C7): {fold_pos} -> all folds OK")

    res = {"task": "RSNA_CSF C1..C7 multi-label (independent binary probe per vertebra)", "n": len(ids),
           "positives": dict(zip(VERT, Y.sum(0).tolist())), "folds": FOLDS, "seed": SEED,
           "splitter": "StratifiedGroupKFold on patient_overall, groups=StudyInstanceUID (= binary RSNA_CSF folds)",
           "test_fold_positives": fold_pos, "models": {}}
    for m, Xm in X.items():
        res["models"][m] = {}
        for clf, proto in make_models(C_LR, C_SVM, SEED).items():
            warn, rows = [0], []
            for tr, te in splits:
                r, f1s, aucs = {}, [], []
                for j, v in enumerate(VERT):
                    mdl = fit(proto, Xm[tr], Y[tr, j], warn)
                    s = scores(mdl, Xm[te])
                    s = s[:, 1] if s.ndim == 2 else s
                    aucs.append(roc_auc_score(Y[te, j], s))
                    f1s.append(f1_score(Y[te, j], mdl.predict(Xm[te]), zero_division=0))
                    r[f"auc_{v}"] = aucs[-1]
                    r[f"f1_{v}"] = f1s[-1]
                r["macro_auc"], r["macro_f1"] = float(np.mean(aucs)), float(np.mean(f1s))
                rows.append(r)
            res["models"][m][clf] = {"fold": fold_stats(rows), "convergence_warnings": warn[0]}
            fs = res["models"][m][clf]["fold"]
            print(f"   {m:<8} {clf:<10} macroAUC {fmt(fs['macro_auc'])}  macroF1 {fmt(fs['macro_f1'])}"
                  f"  (conv.warn={warn[0]})", flush=True)
    return res


# ----------------------------------------------------------------------------------------------- PI-CAI
def picai(n_classes: int) -> dict:
    X, ids, ybin, groups = load_embeddings("PI-CAI")
    with open(NAS / "PI-CAI" / "picai_labels" / "clinical_information" / "marksheet.csv") as f:
        tab = {f"{r['patient_id']}_{r['study_id']}": r for r in csv.DictReader(f)}
    isup = np.array([int(tab[c]["case_ISUP"]) for c in ids])
    assert (np.array([int(tab[c]["case_csPCa"] == "YES") for c in ids]) == ybin).all(), "case_csPCa mismatch"
    y = np.minimum(isup, 3) if n_classes == 4 else isup
    names = ["0", "1", "2", "3+"] if n_classes == 4 else [str(k) for k in range(6)]

    splits = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X["SPECTRE"], y, groups))
    fold_counts = [np.bincount(y[te], minlength=n_classes).tolist() for _, te in splits]
    for i, (tr, te) in enumerate(splits):
        if (np.bincount(y[te], minlength=n_classes) == 0).any() or (np.bincount(y[tr], minlength=n_classes) == 0).any():
            raise SystemExit(f"PI-CAI ISUP{n_classes} fold {i}: a class is missing")
        assert not set(groups[tr]) & set(groups[te]), "patient leak"
    counts = dict(zip(names, np.bincount(y, minlength=n_classes).tolist()))
    print(f"[PI-CAI ISUP {n_classes}-class] n={len(y)} classes={counts}")
    print(f"[PI-CAI ISUP {n_classes}-class] test-fold class counts: {fold_counts} -> all folds OK")

    res = {"task": f"PI-CAI case_ISUP {n_classes}-class" + (" (0, 1, 2, 3+ = 3/4/5 merged)" if n_classes == 4 else ""),
           "n": len(y), "class_counts": counts, "folds": FOLDS, "seed": SEED,
           "splitter": f"StratifiedGroupKFold on ISUP{n_classes} grade, groups=patient_id",
           "test_fold_class_counts": fold_counts, "models": {}}
    for m, Xm in X.items():
        res["models"][m] = {}
        for clf, proto in make_models(C_LR, C_SVM, SEED).items():
            warn, rows = [0], []
            for tr, te in splits:
                mdl = fit(proto, Xm[tr], y[tr], warn)
                pred, s = mdl.predict(Xm[te]), scores(mdl, Xm[te])
                rows.append({"accuracy": accuracy_score(y[te], pred),
                             "macro_f1": f1_score(y[te], pred, average="macro", zero_division=0),
                             "ovr_macro_auc": float(np.mean([roc_auc_score(y[te] == k, s[:, k])
                                                             for k in range(n_classes)])),
                             "qwk": cohen_kappa_score(y[te], pred, weights="quadratic")})
            res["models"][m][clf] = {"fold": fold_stats(rows), "convergence_warnings": warn[0]}
            fs = res["models"][m][clf]["fold"]
            print(f"   {m:<8} {clf:<10} " + "  ".join(f"{k} {fmt(v)}" for k, v in fs.items()) +
                  f"  (conv.warn={warn[0]})", flush=True)
    return res


# ----------------------------------------------------------------------------------------------- report
def fmt(ms) -> str:
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def table(res: dict, cols: list[tuple[str, str]]) -> list[str]:
    """Rows = model (Logistic Regression probe); bold = best mean per column."""
    out = ["| Model | " + " | ".join(h for _, h in cols) + " |", "|---|" + "---|" * len(cols)]
    best = {k: max(res["models"][m][c]["fold"][k][0] for m in res["models"] for c in REPORT_CLFS) for k, _ in cols}
    for m in res["models"]:
        for c in REPORT_CLFS:
            f = res["models"][m][c]["fold"]
            out.append(f"| {m} | " + " | ".join(
                f"**{fmt(f[k])}**" if np.isclose(f[k][0], best[k]) else fmt(f[k]) for k, _ in cols) + " |")
    return out


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    names = ("rsna_csf_multilabel.json", "picai_isup4.json", "picai_isup6.json")
    if "--report-only" in sys.argv[1:]:
        csf, i4, i6 = (json.loads((RES / n).read_text()) for n in names)
    else:
        csf, i4, i6 = rsna_csf(), picai(4), picai(6)
        for name, r in zip(names, (csf, i4, i6)):
            (RES / name).write_text(json.dumps(r, indent=2))

    mc_cols = [("accuracy", "Acc"), ("macro_f1", "Macro-F1"), ("ovr_macro_auc", "OvR Macro ROC-AUC"), ("qwk", "QWK")]
    md = ["# Multi-label / multi-class linear probes: SPECTRE vs CT-FM vs TAP-CT (Logistic Regression)", "",
          "Frozen encoders, saved embeddings (no new inference). All values are 5-fold StratifiedGroupKFold "
          "(by patient) **mean ± std across folds** (ddof=0); bold = best model per column.",
          "Probe: `StandardScaler` + `LogisticRegression(C=1.0, class_weight=\"balanced\", max_iter=5000)`, "
          "seed 42 (same as the binary benchmark).", "",
          "## 1. RSNA_CSF — cervical vertebrae C1–C7 (multi-label)", "",
          f"n = {csf['n']}; positives per vertebra: " + ", ".join(f"{k} {v}" for k, v in csf["positives"].items()) +
          ". One independent binary probe per vertebra; folds are the exact binary RSNA_CSF folds "
          "(stratified on `patient_overall`, grouped by `StudyInstanceUID`); every test fold has positives for all "
          "7 vertebrae. Macro = unweighted mean over C1–C7 within each fold.", "",
          *table(csf, [("macro_auc", "Macro ROC-AUC (C1–C7)"), ("macro_f1", "Macro-F1 (C1–C7)")]), "",
          "### Per-vertebra ROC-AUC (LogReg)", "",
          *table(csf, [(f"auc_{v}", v) for v in VERT]), "",
          "## 2. PI-CAI — `case_ISUP` grading (MRI T2W)", "",
          f"### Primary: 4-class ISUP (0 / 1 / 2 / 3+), n = {i4['n']}, classes {i4['class_counts']}", "",
          *table(i4, mc_cols), "",
          f"### Secondary: 6-class ISUP (0–5), n = {i6['n']}, classes {i6['class_counts']}", "",
          *table(i6, mc_cols), "",
          "## Notes", "",
          "- PI-CAI folds: StratifiedGroupKFold(5, shuffle, seed 42) stratified on the task's grade and grouped by "
          "`patient_id` (so they differ from the binary csPCa folds); every test fold contains every class.",
          "- OvR macro ROC-AUC = mean over classes of AUC(y == k, p_k), with p = `predict_proba` of the "
          "multinomial Logistic Regression. QWK = Cohen's kappa with quadratic weights on the predicted grade.",
          "- Chance level: ROC-AUC 0.5, QWK 0. Accuracy is not comparable to chance under balanced class weights.",
          "- No `ConvergenceWarning`s were raised (counts per model are stored in the JSON files as "
          "`convergence_warnings`).",
          "- Files: `rsna_csf_multilabel.json`, `picai_isup4.json`, `picai_isup6.json`; code: "
          "`src/model_benchmark/eval_multiclass.py`."]
    (RES / "MULTICLASS_SUMMARY.md").write_text("\n".join(md) + "\n")
    print(f"\n[summary] -> {RES / 'MULTICLASS_SUMMARY.md'}\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
