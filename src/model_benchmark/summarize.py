#!/usr/bin/env python
"""Combine per-dataset comparison.json files into an English summary (results/model_benchmark/summary.md)
and a Hebrew summary with a short data-driven comparison (private_notes/MODEL_BENCHMARK_SUMMARY_HE.md).
Only Logistic Regression and only fold mean ± std metrics are reported (never pooled)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_benchmark.evaluate import METRICS, REPORT_CLFS as CLFS, fmt  # noqa: E402

RES_ROOT = Path("/workspace/results/model_benchmark")
HE_OUT = Path("/workspace/private_notes/MODEL_BENCHMARK_SUMMARY_HE.md")
DATASETS = ["PI-CAI", "RSNA_CSF", "PANORAMA", "RSNA_PED"]
INFO = {  # dataset -> (modality EN, task EN, modality HE, task HE)
    "PI-CAI": ("MRI (prostate T2W)", "csPCa vs none", "MRI (ערמונית, T2W)", "סרטן ערמונית משמעותי קלינית מול ללא"),
    "RSNA_CSF": ("CT (cervical spine)", "any fracture vs none", "CT (עמוד שדרה צווארי)", "שבר צווארי מול ללא שבר"),
    "PANORAMA": ("CT (abdomen)", "PDAC vs non-PDAC", "CT (בטן)", "PDAC מול ללא PDAC"),
    "RSNA_PED": ("CT (chest, CTPA)", "PE present vs absent", "CT (חזה, CTPA)", "תסחיף ריאתי: קיים מול לא קיים"),
}
ORDER = ["SPECTRE", "CT-FM", "TAP-CT"]
DIM = {"SPECTRE": 1080, "CT-FM": 512, "TAP-CT": 768}


def best_auc(r: dict) -> float:
    return max(r[c]["roc_auc"][0] for c in CLFS if c in r)


def table(comps: dict, he: bool) -> list[str]:
    hdr = (["מאגר", "מודאליות", "משימה", "מודל", "n"] if he else ["Dataset", "Modality", "Task", "Model", "n"])
    cols = [f"{c} {m}" for c in CLFS for _, m in METRICS]
    out = ["| " + " | ".join(hdr + cols) + " |", "|" + "---|" * (len(hdr) + len(cols))]
    for ds, comp in comps.items():
        mods = comp["models"]
        best = {(c, k): max(r[c][k][0] for r in mods.values() if c in r) for c in CLFS for k, _ in METRICS}
        for i, m in enumerate([m for m in ORDER if m in mods]):
            r = mods[m]
            mod_en, task_en, mod_he, task_he = INFO[ds]
            lead = [ds, mod_he if he else mod_en, task_he if he else task_en] if i == 0 else ["", "", ""]
            cells = [(f"**{fmt(r[c][k])}**" if abs(r[c][k][0] - best[(c, k)]) < 1e-12 else fmt(r[c][k]))
                     if c in r else "n/a" for c in CLFS for k, _ in METRICS]
            out.append("| " + " | ".join(lead + [m, str(r["n"])] + cells) + " |")
    return out


def main() -> None:
    comps = {}
    for ds in DATASETS:
        p = RES_ROOT / ds / "comparison.json"
        if p.exists():
            comps[ds] = json.loads(p.read_text())
        else:
            print(f"[summary] missing {p} (dataset failed or not run yet)")
    if not comps:
        raise SystemExit("[summary] no comparison.json found")

    en = ["# Model benchmark: SPECTRE vs CT-FM vs TAP-CT (binary, Logistic Regression linear probe)", "",
          "Frozen encoders, one embedding per scan, Logistic Regression linear probe. Values are 5-fold StratifiedGroupKFold "
          "(by patient) **mean ± std across folds**; bold = best model per dataset and column.", ""]
    en += table(comps, he=False)
    en += ["", "## LogReg ROC-AUC per dataset", "",
           "| Dataset | " + " | ".join(ORDER) + " | Winner |", "|---|---|---|---|---|"]
    for ds, comp in comps.items():
        aucs = {m: best_auc(comp["models"][m]) for m in ORDER if m in comp["models"]}
        en.append(f"| {ds} | " + " | ".join(f"{aucs[m]:.3f}" if m in aucs else "n/a" for m in ORDER) +
                  f" | {max(aucs, key=aucs.get)} |")
    en += ["", "## Methodology", "",
           "- **SPECTRE** (`cclaess/SPECTRE`): 1080-d feature-combiner CLS; HU [-1000, 1000] -> [0, 1], RAS, "
           "0.5×0.5×1.0 mm, 512×512×256 ROI, 4×4×4 grid of 128×128×64 crops, bf16. Results reused unchanged from "
           "`results/spectre_benchmark/`.",
           "- **CT-FM** (`project-lighter/ct_fm_feature_extractor`): 512-d global-average-pooled last feature map; "
           "SPL, 3×1×1 mm, foreground crop, HU [-1024, 2048] -> [0, 1], pad to ×16, fp16 autocast "
           "(defaults of `src/extract_ct_fm.py`).",
           "- **TAP-CT** (`fomofo/tap-ct-b-3d@7694ac2`): 768-d CLS from one whole-volume forward pass; LPS, in-plane "
           "resize 224×224, z-pad ×4, HU clip [-1008, 822], z-score, fp32 with SDPA attention "
           "(defaults of `src/extract_tap_ct.py`).",
           "- **PI-CAI is MRI (T2W).** For every model, HU windowing is replaced by per-volume 0.5–99.5 percentile "
           "scaling mapped to the model's input range ([0, 1] for SPECTRE/CT-FM, the [-1008, 822] window before "
           "z-scoring for TAP-CT). All three models were pretrained on CT, so PI-CAI is out of domain for all.",
           "- **RSNA_PED** (7,122 CTPA studies; the 157 indeterminate studies are excluded): PE present "
           "(`negative_exam_for_pe=0`) vs absent. There is no patient ID, so the CV group is `StudyInstanceUID`. "
           "CT-FM and TAP-CT were extracted in one overnight pass (`run_rsna_ped_overnight.sh`, 0 failed scans) and "
           "share SPECTRE's exact case order, labels and groups, so all three models use identical folds.",
           "- **Probe:** `StandardScaler` inside the pipeline + `LogisticRegression` (C=1.0, "
           "`class_weight=\"balanced\"`, max_iter=5000); same case order and seed as SPECTRE, so folds are identical when the case "
           "sets match. Pooled out-of-fold rows are omitted.",
           "- Per-dataset details: `<dataset>/comparison.md`, `<dataset>/{ct_fm,tap_ct}_eval.json`."]
    (RES_ROOT / "summary.md").write_text("\n".join(en) + "\n")
    print(f"[summary] -> {RES_ROOT / 'summary.md'}")

    he = ['<div dir="rtl">', "", "# השוואת מודלים: SPECTRE מול CT-FM מול TAP-CT (סיווג בינארי, Linear Probe עם Logistic Regression)", "",
          "מקודדים קפואים, וקטור אחד לכל סריקה, ומעליו Logistic Regression ‏(C=1.0, ‏class_weight=\"balanced\"). הערכים הם ממוצע ± סטיית תקן על פני 5 קיפולים "
          "(StratifiedGroupKFold לפי מטופל). בכל מאגר ועמודה, הערך הטוב ביותר מודגש.", "", "</div>", ""]
    he += table(comps, he=True)
    he += ["", '<div dir="rtl">', "", "## ניתוח והשוואה (נוצר אוטומטית מהתוצאות)", ""]
    for ds, comp in comps.items():
        aucs = {m: best_auc(comp["models"][m]) for m in ORDER if m in comp["models"]}
        win = max(aucs, key=aucs.get)
        rest = ", ".join(f"{m} {aucs[m]:.3f}" for m in ORDER if m in aucs and m != win)
        he.append(f"- **{ds}** ({INFO[ds][2]}): המודל המוביל הוא **{win}**, עם ROC-AUC ‏(LogReg) של {aucs[win]:.3f} "
                  f"(לעומת {rest}).")
    he += ["",
           "**הקשר לפירוש התוצאות:**",
           "- SPECTRE מקודד את הסריקה ברזולוציה גבוהה (0.5×0.5×1 מ\"מ) דרך רשת של 64 חיתוכים, ומייצר וקטור בממד 1080. "
           "CT-FM עובד ברזולוציה גסה יותר (3×1×1 מ\"מ), עם וקטור בממד 512 שמתקבל מ-pooling ממוצע. "
           "TAP-CT מקטין כל פרוסה ל-224×224 ומחזיר טוקן CLS בממד 768. "
           "ההבדלים ברזולוציה ובאופן ה-pooling משפיעים במיוחד על ממצאים קטנים ומוקדיים, כמו שברים או נגעים בערמונית.",
           "- PI-CAI הוא MRI, וכל שלושת המודלים אומנו מראש על CT בלבד. לכן הפער מהמשימות האחרות משקף גם פער תחום "
           "(domain shift) ולא רק את קושי המשימה.",
           "- RSNA_PED ‏(7,122 סריקות CTPA, בלי 157 המקרים הבלתי חד-משמעיים) הוא המאגר הגדול ביותר. "
           "תסחיף ריאתי הוא ממצא מוקדי בכלי הדם, ו-SPECTRE מבחין בו הרבה יותר טוב משני המודלים האחרים, "
           "שנשארים קרוב ל-0.63–0.64.",
           "", "</div>"]
    HE_OUT.parent.mkdir(parents=True, exist_ok=True)
    HE_OUT.write_text("\n".join(he) + "\n")
    print(f"[summary] -> {HE_OUT}")


if __name__ == "__main__":
    main()
