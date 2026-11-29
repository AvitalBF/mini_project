"""Linear-probe evaluation for CT-FM / TAP-CT embeddings plus side-by-side comparison with SPECTRE.

Uses spectre_benchmark.evaluate.cv unchanged: 5-fold StratifiedGroupKFold(patient), seed 42, StandardScaler
inside the pipeline, LogReg C=1.0 / LinearSVC C=0.01, class_weight="balanced". Both probes are still fit and stored in
the *_eval.json files, but comparison tables report only Logistic Regression (REPORT_CLFS) and only the per-fold
mean ± std ("fold"), never the pooled rows.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from evaluate_embeddings import make_models
from spectre_benchmark.evaluate import cv

SPECTRE_RES = Path("/workspace/results/spectre_benchmark")
METRICS = [("accuracy", "Acc"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC")]
CLFS = ["LogReg", "LinearSVM"]  # fit and stored in *_eval.json
REPORT_CLFS = ["LogReg"]        # shown in comparison / summary tables


def eval_npz(npz: Path, out_json: Path, folds=5, repeats=1, seed=42, C_lr=1.0, C_svm=0.01) -> dict:
    d = np.load(npz, allow_pickle=False)
    X, y, groups = d["embeddings"].astype(np.float64), d["labels"].astype(int), d["groups"]
    names = [str(n) for n in d["class_names"]]
    counts = np.bincount(y, minlength=len(names))
    n_groups_min = min(len(np.unique(groups[y == c])) for c in range(len(names))) if counts.min() > 0 else 0
    k = min(folds, n_groups_min)
    res = {"dataset": str(d["dataset"]), "task": str(d["task"]), "model_id": str(d["model_id"]), "n": int(len(y)),
           "dim": int(X.shape[1]), "class_counts": dict(zip(names, counts.tolist())), "folds": k, "repeats": repeats,
           "splitter": "StratifiedGroupKFold(patient)", "preprocessing": str(d["preprocessing"]), "models": {}}
    if k < 2:
        res["skipped"] = "too few patients per class"
    else:
        for name, proto in make_models(C_lr, C_svm, seed).items():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                warnings.filterwarnings("ignore", message=".*least populated class.*")
                warnings.filterwarnings("ignore", message=".*Only one class.*")
                fold, pooled, cm = cv(X, y, groups, len(names), proto, k, repeats, seed)
            res["models"][name] = {"fold": fold, "pooled": pooled, "confusion": cm.tolist()}
            print(f"   {res['model_id'][:28]:<28} {name:<10} fold " +
                  " ".join(f"{m:.3f}±{s:.3f}" for m, s in fold.values()), flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2))
    return res


def fmt(ms) -> str:
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def write_comparison(dataset: str, res_dir: Path, spectre_dir: Path = SPECTRE_RES) -> dict:
    """Side-by-side SPECTRE / CT-FM / TAP-CT (LogReg, fold mean ± std only) -> comparison.{json,md}."""
    entries = {}
    sp = spectre_dir / dataset / "spectre_eval.json"
    if sp.exists():
        entries["SPECTRE"] = json.loads(sp.read_text())
    for key, label in (("ct_fm", "CT-FM"), ("tap_ct", "TAP-CT")):
        p = res_dir / f"{key}_eval.json"
        if p.exists():
            entries[label] = json.loads(p.read_text())
    comp = {"dataset": dataset, "metric_source": "fold mean ± std (5-fold StratifiedGroupKFold by patient)",
            "models": {m: {"model_id": r.get("model_id", "cclaess/SPECTRE"), "n": r["n"],
                           "class_counts": r["class_counts"], "preprocessing": r["preprocessing"],
                           **{c: r["models"][c]["fold"] for c in REPORT_CLFS if c in r.get("models", {})}}
                       for m, r in entries.items()}}
    (res_dir / "comparison.json").write_text(json.dumps(comp, indent=2))

    task = next(iter(entries.values()))["task"] if entries else ""
    lines = [f"# {dataset}: SPECTRE vs CT-FM vs TAP-CT (Logistic Regression linear probe)", "", f"Task: {task}  ",
             "Metrics: 5-fold StratifiedGroupKFold (by patient) **mean ± std across folds**; "
             "best value per column in bold.", "",
             "| Model | n | " + " | ".join(f"{c} {m}" for c in REPORT_CLFS for _, m in METRICS) + " |",
             "|---|---|" + "---|" * (len(REPORT_CLFS) * len(METRICS))]
    best = {(c, k): max((r[c][k][0] for r in comp["models"].values() if c in r), default=None)
            for c in REPORT_CLFS for k, _ in METRICS}
    for m, r in comp["models"].items():
        cells = []
        for c in REPORT_CLFS:
            for k, _ in METRICS:
                if c not in r:
                    cells.append("n/a")
                    continue
                s = fmt(r[c][k])
                cells.append(f"**{s}**" if np.isclose(r[c][k][0], best[(c, k)]) else s)
        lines.append(f"| {m} | {r['n']} | " + " | ".join(cells) + " |")
    lines += ["", "Preprocessing:"] + [f"- {m}: `{r['preprocessing']}`" for m, r in comp["models"].items()]
    (res_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    print(f"[compare] -> {res_dir}/comparison.{{md,json}}", flush=True)
    return comp
