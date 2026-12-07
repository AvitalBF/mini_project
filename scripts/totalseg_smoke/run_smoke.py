"""TotalSegmentator smoke test: 3 scans/dataset with --ml --fast, 1 scan/dataset with --ml (1.5 mm).
Read-only on the NAS; scratch lives under /workspace/totalseg_smoke_test/_scratch and is deleted."""
import json
import shutil
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from spectre_benchmark.datasets import NAS, Case, Panorama, RSNACSF  # noqa: E402
from totalsegmentator.map_to_binary import class_map  # noqa: E402
from totalsegmentator.python_api import totalsegmentator  # noqa: E402

OUT = Path("/workspace/totalseg_smoke_test")  # masks + scratch (gitignored)
RES = Path(__file__).resolve().parents[2] / "results" / "totalseg_qc" / "smoke_test"
SCR = OUT / "_scratch"
NAME2ID = {v: k for k, v in class_map["total"].items()}
TARGETS = {
    "MosMedData": [n for n in NAME2ID if n.startswith("lung_")],
    "RSNA_CSF": [f"vertebrae_C{i}" for i in range(1, 8)],
    "PANORAMA": ["pancreas"],
}


class MosMed:
    def cases(self):
        fs = sorted((NAS / "MosMed/studies").glob("CT-*/*.nii.gz"))
        return [Case(f.name.split(".")[0], 0, "", str(f)) for f in fs]

    def materialize(self, c, tmp):  # native NIfTI on NAS: read in place, no copy
        return Path(c.source)


def pick(cases, n=3):  # deterministic spread across the list
    idx = np.linspace(0, len(cases) - 1, n).round().astype(int)
    return [cases[i] for i in idx]


def check(seg_path, ds):
    img = nib.load(str(seg_path))
    a = np.asarray(img.dataobj)
    vml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    labels = np.unique(a)
    tv = {}
    for name in TARGETS[ds]:
        tv[name] = round(int((a == NAME2ID[name]).sum()) * vml, 1)
    return {"n_labels": int((labels > 0).sum()), "nonempty": bool((labels > 0).any()), "target_ml": tv}


def main():
    datasets = {"MosMedData": MosMed(), "RSNA_CSF": RSNACSF(), "PANORAMA": Panorama()}
    rows = []
    for ds, ad in datasets.items():
        for k, c in enumerate(pick(ad.cases())):
            modes = ["fast", "full"] if k == 0 else ["fast"]
            tmp = SCR / f"{ds}_{c.case_id}"
            tmp.mkdir(parents=True, exist_ok=True)
            try:
                t0 = time.time()
                src = ad.materialize(c, tmp)
                io_s = time.time() - t0
                shape = nib.load(str(src)).shape
                for mode in modes:
                    out = OUT / mode / f"{ds}__{c.case_id}.nii.gz"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    t1 = time.time()
                    totalsegmentator(str(src), str(out), ml=True, fast=(mode == "fast"), quiet=True, device="gpu")
                    seg_s = time.time() - t1
                    r = {"dataset": ds, "case": c.case_id, "mode": mode, "shape": list(shape),
                         "io_s": round(io_s, 1), "seg_s": round(seg_s, 1), "total_s": round(io_s + seg_s, 1),
                         "size_mb": round(out.stat().st_size / 2**20, 2), **check(out, ds)}
                    rows.append(r)
                    print(json.dumps(r), flush=True)
            except Exception as e:  # keep going; report the failure
                rows.append({"dataset": ds, "case": c.case_id, "mode": "error", "error": repr(e)})
                print("ERROR", ds, c.case_id, repr(e), flush=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(SCR, ignore_errors=True)
    (RES / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
