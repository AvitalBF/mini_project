"""Linear-probe evaluation, identical to src/evaluate_embeddings.py except for the splitter.

Same models (StandardScaler + LogReg C=1 / LinearSVC C=0.01, class_weight="balanced"), same metrics
(accuracy, macro-F1, ROC-AUC; fold mean±std and pooled out-of-fold), 5-fold CV.
Difference: StratifiedGroupKFold on patient id, because PI-CAI (1500 studies / 1476 patients) and
PANORAMA (2238 / 2224) have repeat studies, which plain StratifiedKFold would leak across folds.
For RSNA_CSF / RSNA_PE each study is its own group, which is equivalent to StratifiedKFold.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from evaluate_embeddings import make_models, metrics, scores_full


def cv(X, y, groups, n_classes, proto, folds, repeats, seed):
    fold_rows, pooled_rows, cms = [], [], []
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        oof_pred = np.empty(len(y), dtype=int)
        oof_s = np.empty(len(y)) if n_classes == 2 else np.empty((len(y), n_classes))
        for tr, te in sgkf.split(X, y, groups):
            m = clone(proto).fit(X[tr], y[tr])
            pred, s = m.predict(X[te]), scores_full(m, X[te], n_classes)
            oof_pred[te], oof_s[te] = pred, s
            fold_rows.append(metrics(y[te], pred, s, n_classes))
        pooled_rows.append(metrics(y, oof_pred, oof_s, n_classes))
        cms.append(confusion_matrix(y, oof_pred, labels=np.arange(n_classes)))

    def agg(rows):
        return {k: (float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))) for k in rows[0]}

    return agg(fold_rows), agg(pooled_rows), np.mean(cms, 0)


def run_eval(npz: Path, results_dir: Path, folds=5, repeats=1, seed=42, C_lr=1.0, C_svm=0.01) -> dict:
    d = np.load(npz, allow_pickle=False)
    X, y, groups = d["embeddings"].astype(np.float64), d["labels"].astype(int), d["groups"]
    names = [str(n) for n in d["class_names"]]
    n_classes = len(names)
    counts = np.bincount(y, minlength=n_classes)
    n_groups_min = min(len(np.unique(groups[y == c])) for c in range(n_classes)) if counts.min() > 0 else 0
    k = min(folds, n_groups_min)
    print(f"[eval] {npz}: X={X.shape} classes={dict(zip(names, counts.tolist()))}")
    res = {"dataset": str(d["dataset"]), "task": str(d["task"]), "n": int(len(y)),
           "class_counts": dict(zip(names, counts.tolist())), "folds": k, "repeats": repeats,
           "splitter": "StratifiedGroupKFold(patient)", "preprocessing": str(d["preprocessing"]), "models": {}}
    if k < 2:
        print(f"[eval] skipped: need >=2 patients per class, have {counts.tolist()}")
        res["skipped"] = "too few samples per class"
    else:
        if k < folds:
            print(f"[eval] using {k}-fold CV (smallest class has {n_groups_min} patients) -- smoke-test sized")
        print(f"   {'model':<10} {'':>7} {'accuracy':>15} {'macro_F1':>15} {'ROC_AUC':>15}")
        for name, proto in make_models(C_lr, C_svm, seed).items():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                warnings.filterwarnings("ignore", message=".*least populated class.*")
                warnings.filterwarnings("ignore", message=".*Only one class.*")
                fold, pooled, cm = cv(X, y, groups, n_classes, proto, k, repeats, seed)
            for tag, r in (("fold", fold), ("pooled", pooled)):
                print(f"   {name:<10} {tag:>7} " + " ".join(f"{m:>7.3f} ± {s:<5.3f}" for m, s in r.values()))
            res["models"][name] = {"fold": fold, "pooled": pooled, "confusion": cm.tolist()}

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "spectre_eval.json").write_text(json.dumps(res, indent=2))
    lines = [f"# SPECTRE linear probe — {res['dataset']}", "",
             f"Task: {res['task']}  ", f"n = {res['n']} {res['class_counts']}, {k}-fold {res['splitter']} x{repeats}  ",
             f"Preprocessing: `{res['preprocessing']}`", ""]
    if res["models"]:
        lines += ["| Model | Split | Accuracy | Macro-F1 | ROC-AUC |", "|---|---|---|---|---|"]
        for name, r in res["models"].items():
            for tag in ("fold", "pooled"):
                lines.append(f"| {name} | {tag} | " + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in r[tag].values()) + " |")
    else:
        lines.append(f"Evaluation skipped: {res.get('skipped')}")
    (results_dir / "spectre_eval.md").write_text("\n".join(lines) + "\n")
    print(f"[eval] saved -> {results_dir}/spectre_eval.{{json,md}}")
    return res
