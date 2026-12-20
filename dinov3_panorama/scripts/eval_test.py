"""Final evaluation on the held-out PANORAMA test split (331 studies) for E0 (2D, 2.5D), E3 (2D, 2.5D), E7_ls (winner).

Run (from dinov3_panorama/):  OMP_NUM_THREADS=2 nice -n 10 python scripts/eval_test.py [--smoke]

Protocol (everything chosen on VAL only, then frozen):
  - scan aggregation rule per model = best val scan ROC-AUC among Max / Top-2 / Top-3 / Top-5 / MeanPool / GeMPool(p=3)
  - binary thresholds on that rule: Youden's J and >= 90% sensitivity, both on val scan scores
Test (CT studies, PDAC vs non-PDAC, incl. automatic-mask PDAC):
  - scan ROC-AUC for every rule with 5,000 patient-level bootstrap 95% CIs; binary metrics at the val thresholds
  - localization on MANUAL-mask PDAC test studies only: within-scan slice ROC-AUC (label 1 vs 0, -1 excluded) and
    P@K (K = 1, 3, 5; a hit = a top-K slice with lesion_px > 0), mean over studies with study-bootstrap CIs
  - shortcut audit: slice AUC positives vs same-patient negatives (manual PDAC studies) and vs non-PDAC negatives;
    scanner breakdown (counts per class, per-scanner scan AUC where both classes have >= 5 studies)
Outputs: results/panorama_summary.json, results/test_scan_preds.csv
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import AGGS, PREDS_DIR, RESULTS_DIR, SPLITS_DIR, auc, bootstrap_ci, scan_scores

N_BOOT = 5000


def binary(y, s, thr):
    y, pred = np.asarray(y).astype(int), (np.asarray(s) >= thr).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    tn, fn = int(((pred == 0) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return {"threshold": float(thr), "sensitivity": sens, "specificity": spec, "balanced_acc": (sens + spec) / 2,
            "f1": 2 * prec * sens / max(prec + sens, 1e-12), "TP": tp, "FP": fp, "TN": tn, "FN": fn}


def thresholds(y, s):
    y, s = np.asarray(y), np.asarray(s)
    cand = np.unique(s)
    sens = np.array([((s >= t) & (y == 1)).sum() / (y == 1).sum() for t in cand])
    spec = np.array([((s < t) & (y == 0)).sum() / (y == 0).sum() for t in cand])
    return float(cand[np.argmax(sens + spec - 1)]), float(cand[sens >= 0.90].max())


def localization(pred, studies, n_boot):
    """Within-scan slice AUC and P@K on manual-mask PDAC studies."""
    ids = studies[(studies.scan_label == 1) & (studies.mask_type == "manual")].study_id
    per = []
    for sid, g in pred[pred.study_id.isin(ids)].groupby("study_id"):
        lab = g[g.slice_label >= 0]
        row = {"study_id": sid, "auc": auc(lab.slice_label.values, lab.prob.values)}
        top = g.sort_values("prob", ascending=False)
        for k in (1, 3, 5):
            row[f"P@{k}"] = float((top.lesion_px.values[:k] > 0).mean())
        per.append(row)
    per = pd.DataFrame(per)
    out = {"n_studies": len(per)}
    for c in ["auc", "P@1", "P@3", "P@5"]:
        v = per[c].values
        ok = ~np.isnan(v)
        out[c if c != "auc" else "within_scan_slice_auc"] = {
            "mean": float(np.nanmean(v)), "n": int(ok.sum()),
            "ci95": bootstrap_ci(lambda idx: float(np.nanmean(v[idx])), np.arange(len(v))[ok], n=n_boot)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    n_boot = 200 if a.smoke else N_BOOT
    studies = pd.read_csv(SPLITS_DIR / f"panorama_studies{sfx}.csv", dtype={"patient": str})
    if a.smoke:  # smoke: same tiny set plays val and test, only to exercise the code path
        studies = pd.concat([studies.assign(split="val"), studies.assign(split="test")])
    winner = json.loads((RESULTS_DIR / f"mode_decision{sfx}.json").read_text())["winner"]
    models = {"E0_2d": "E0_2d", "E0_25d": "E0_25d", "E3_2d": "E3_2d", "E3_25d": "E3_25d", f"E7_ls_{winner}": f"E7_ls_{winner}"}
    summary = {"protocol": __doc__.split("Outputs:")[0].strip(), "n_boot": n_boot, "input_mode_decision":
               json.loads((RESULTS_DIR / f"mode_decision{sfx}.json").read_text()), "models": {}}
    test_rows = []
    for name, tag in models.items():
        pred = pd.read_csv(PREDS_DIR / f"{tag}{sfx}.csv")
        if a.smoke:
            pred = pd.concat([pred.assign(split="val"), pred.assign(split="test")])
        sc = {s: scan_scores(pred[pred.split == s], studies[studies.split == s]) for s in ("val", "test")}
        val_auc = {r: auc(sc["val"].scan_label, sc["val"][r]) for r in AGGS}
        rule = max(val_auc, key=val_auc.get)
        thr_j, thr_s90 = thresholds(sc["val"].scan_label, sc["val"][rule])
        t = sc["test"].reset_index(drop=True)
        groups = t.patient.values
        test_auc = {}
        for r in AGGS:
            y, s = t.scan_label.values, t[r].values
            test_auc[r] = {"auc": auc(y, s), "ci95": bootstrap_ci(lambda idx: auc(y[idx], s[idx]), groups, n=n_boot)}
        tp = pred[pred.split == "test"]
        tst = studies[studies.split == "test"]
        same_pat_neg = tp.study_id.isin(tst[(tst.scan_label == 1) & (tst.mask_type == "manual")].study_id) & (tp.slice_label == 0)
        nonpdac_neg = tp.study_id.isin(tst[tst.scan_label == 0].study_id)
        pos = tp.slice_label == 1
        shortcut = {"slice_auc_pos_vs_same_patient_negs": auc(np.r_[np.ones(pos.sum()), np.zeros(same_pat_neg.sum())],
                                                              np.r_[tp.prob[pos], tp.prob[same_pat_neg]]),
                    "slice_auc_pos_vs_nonpdac_negs": auc(np.r_[np.ones(pos.sum()), np.zeros(nonpdac_neg.sum())],
                                                         np.r_[tp.prob[pos], tp.prob[nonpdac_neg]]),
                    "n_pos_slices": int(pos.sum()), "n_same_patient_neg": int(same_pat_neg.sum()),
                    "n_nonpdac_neg_slices": int(nonpdac_neg.sum())}
        scn = t.merge(tst[["study_id", "scanner"]], on="study_id")
        per_scanner = {}
        for sc_name, g in scn.groupby(scn.scanner.fillna("unknown")):
            n1, n0 = int(g.scan_label.sum()), int((g.scan_label == 0).sum())
            per_scanner[str(sc_name)] = {"n_pdac": n1, "n_non_pdac": n0,
                                         "scan_auc": auc(g.scan_label, g[rule]) if min(n1, n0) >= 5 else None}
        shortcut["scanner_breakdown_test"] = per_scanner
        summary["models"][name] = {
            "val_scan_auc_by_rule": val_auc, "chosen_rule": rule, "test_scan_auc": test_auc,
            "test_primary": test_auc[rule], "thresholds_from_val": {"youden": thr_j, "sens90": thr_s90},
            "test_binary": {"youden": binary(t.scan_label, t[rule], thr_j), "sens90": binary(t.scan_label, t[rule], thr_s90)},
            "localization_manual_pdac_test": localization(tp, tst, n_boot), "shortcut_audit": shortcut,
            "train_info": json.loads((RESULTS_DIR / f"train_{tag}{sfx}.json").read_text()) if
            (RESULTS_DIR / f"train_{tag}{sfx}.json").exists() else None}
        test_rows.append(t.assign(model=name))
    pd.concat(test_rows).to_csv(RESULTS_DIR / f"test_scan_preds{sfx}.csv", index=False)
    (RESULTS_DIR / f"panorama_summary{sfx}.json").write_text(json.dumps(summary, indent=2, default=float))

    print(f"\nInput mode (by E3 val slice AUC): {winner} | test n = {(studies.split == 'test').sum()} | bootstrap {n_boot}x")
    print("| Model | Val slice AUC | Rule (val) | Test scan AUC [95% CI] | Loc. slice AUC | P@1 | P@3 | Same-pt slice AUC |")
    print("|---|---|---|---|---|---|---|---|")
    for name, d in summary["models"].items():
        tp_ = d["test_primary"]
        loc = d["localization_manual_pdac_test"]
        vs = d["train_info"]["val_slice_auc"] if d["train_info"] else float("nan")
        print(f"| {name} | {vs:.3f} | {d['chosen_rule']} | {tp_['auc']:.3f} [{tp_['ci95'][0]:.3f}-{tp_['ci95'][1]:.3f}] | "
              f"{loc['within_scan_slice_auc']['mean']:.3f} | {loc['P@1']['mean']:.2f} | {loc['P@3']['mean']:.2f} | "
              f"{d['shortcut_audit']['slice_auc_pos_vs_same_patient_negs']:.3f} |")


if __name__ == "__main__":
    main()
