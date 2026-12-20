"""Reproducible patient-grouped PANORAMA split (seed 42) -> splits/panorama_split.csv.

No fixed PANORAMA train/val/test split exists in src/spectre_benchmark (it only does 5-fold StratifiedGroupKFold CV
by patient) and the public PANORAMA release has no split column, so we build one:
  test : 331 studies = 71 manual-mask PDAC + 29 automatic-mask PDAC + 231 non-PDAC   (SliceHeads-style proportions)
  val  : 331 studies, same composition
  train: the remaining 1,576 studies
Whole patients are assigned (zero patient overlap). Strata: manual PDAC / automatic PDAC / non-PDAC.

Run (from dinov3_panorama/):  python scripts/make_split.py
"""
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace/src")
from spectre_benchmark.datasets import _read_xlsx  # noqa: E402

from common import LABELS, SEED, SPLITS_DIR  # noqa: E402

TARGET = {"manual_pdac": 71, "auto_pdac": 29, "non_pdac": 231}


def main():
    rows = _read_xlsx(LABELS / "clinical_information.xlsx")
    man = {p.name[:-7] for p in (LABELS / "manual_labels").glob("*.nii.gz")}
    aut = {p.name[:-7] for p in (LABELS / "automatic_labels").glob("*.nii.gz")}
    df = pd.DataFrame({"study_id": [r["PANORAMA_study_id"] for r in rows],
                       "patient": [str(r["PANORAMA_patient_id"]) for r in rows],
                       "scan_label": [int(r["label"] == "PDAC") for r in rows],
                       "scanner": [r.get("scanner") for r in rows]})
    assert df.study_id.is_unique and set(df.study_id) == man | aut and not man & aut
    df["mask_type"] = np.where(df.study_id.isin(man), "manual", "automatic")
    df["stratum"] = np.where(df.scan_label == 0, "non_pdac", np.where(df.mask_type == "manual", "manual_pdac", "auto_pdac"))

    rng = np.random.default_rng(SEED)
    patients = sorted(df.patient.unique())
    rng.shuffle(patients)
    by_pat = {p: collections.Counter(g.stratum) for p, g in df.groupby("patient")}
    assign = {}
    for split in ("test", "val"):
        cnt = collections.Counter()
        for p in patients:
            if p in assign:
                continue
            c = by_pat[p]
            if all(cnt[s] + c[s] <= TARGET[s] for s in c):
                assign[p] = split
                cnt.update(c)
            if cnt == collections.Counter(TARGET):
                break
        assert cnt == collections.Counter(TARGET), (split, cnt)
    df["split"] = df.patient.map(assign).fillna("train")

    sets = {s: set(df.patient[df.split == s]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out = df[["study_id", "patient", "split", "scan_label", "mask_type", "stratum", "scanner"]].sort_values("study_id")
    path = SPLITS_DIR / "panorama_split.csv"
    if path.exists():  # idempotent: never silently change an existing split
        old = pd.read_csv(path, dtype={"patient": str})
        assert old[["study_id", "split"]].equals(out[["study_id", "split"]].reset_index(drop=True)), "split changed!"
    out.to_csv(path, index=False)
    t = pd.crosstab(out.split, out.stratum)
    print(t.to_string())
    print(f"patients: {out.patient.nunique()} | patient overlap between splits: 0 | saved {path}")


if __name__ == "__main__":
    main()
