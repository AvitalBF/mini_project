"""Quantitative QC of the overnight TotalSegmentator (--ml --fast) outputs. Read-only on all masks.

Writes:  results/totalseg_qc/qc_report.md (human summary) and results/totalseg_qc/qc_stats.csv (one row per mask, used by qc_previews.py).
Run:     python scripts/qc_check.py [--workers N]
"""
import argparse
import csv
import re
import time
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from totalsegmentator.map_to_binary import class_map

REPO = Path(__file__).resolve().parents[1]
OUT = Path("/workspace/totalseg_outputs")  # masks + overnight.log (gitignored)
QC_DIR = REPO / "results" / "totalseg_qc"
MOSMED_SRC = Path("/workspace/mosmed_full_data/mosmed_data_unzipped/studies")
LOG = OUT / "overnight.log"
N_EXPECTED = {"MosMedData": 1110, "PANORAMA": 2238}

TOTAL = class_map["total"]
LUNG_IDS = sorted(k for k, v in TOTAL.items() if v.startswith("lung_") and "lobe" in v)
PANCREAS_IDS = [k for k, v in TOTAL.items() if v == "pancreas"]
assert len(LUNG_IDS) == 5 and len(PANCREAS_IDS) == 1, (LUNG_IDS, PANCREAS_IDS)
TARGET = {"MosMedData": ("lungs (5 lobes)", LUNG_IDS), "PANORAMA": ("pancreas", PANCREAS_IDS)}
MAXLAB = max(TOTAL) + 1
SMALL_FRAC = 0.25  # flag a target volume below 25% of the dataset median


def scan_one(args):
    ds, path = args
    path = Path(path)
    row = {"dataset": ds, "case": path.name[:-7], "bytes": path.stat().st_size,
           "error": "", "shape": "", "n_labels": 0, "fg_ml": 0.0, "target_ml": 0.0, "parts_found": 0}
    ids = TARGET[ds][1]
    for i in ids:
        row[f"ml_{TOTAL[i]}"] = 0.0
    try:
        img = nib.load(str(path))
        arr = np.asanyarray(img.dataobj)
        if arr.dtype.kind == "f":
            arr = np.rint(arr)
        if arr.dtype != np.uint8:
            arr = arr.astype(np.int64)
        cnt = np.zeros(MAXLAB, np.int64)
        for z in range(0, arr.shape[2], 32):  # slab-wise: avoids an 8x int64 copy of 1-Gvoxel masks
            cnt += np.bincount(arr[:, :, z:z + 32].ravel(), minlength=MAXLAB)[:MAXLAB]
        vox_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
        row["shape"] = "x".join(map(str, arr.shape))
        row["n_labels"] = int((cnt[1:] > 0).sum())
        row["fg_ml"] = float(cnt[1:].sum()) * vox_ml
        for i in ids:
            row[f"ml_{TOTAL[i]}"] = float(cnt[i]) * vox_ml
        row["target_ml"] = sum(float(cnt[i]) for i in ids) * vox_ml
        row["parts_found"] = int(sum(cnt[i] > 0 for i in ids))
        if ds == "MosMedData":  # header-only geometry check against the source CT
            src = next(MOSMED_SRC.glob(f"CT-*/{path.name}"), None)
            if src is not None and tuple(nib.load(str(src)).shape[:3]) != arr.shape[:3]:
                row["error"] = f"shape mismatch vs CT {nib.load(str(src)).shape}"
    except Exception as e:  # unreadable / truncated
        row["error"] = f"unreadable: {type(e).__name__}: {e}"[:200]
    return row


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024


def flag(rows, ds):
    """Return (anomaly list sorted by severity, small-volume threshold)."""
    ok = [r for r in rows if not r["error"] and r["target_ml"] > 0]
    med = float(np.median([r["target_ml"] for r in ok])) if ok else 0.0
    thr = SMALL_FRAC * med
    n_parts = len(TARGET[ds][1])
    out = []
    for r in rows:
        if r["error"]:
            out.append((0, r, r["error"]))
        elif r["fg_ml"] == 0:
            out.append((1, r, "empty mask (no labels at all)"))
        elif r["target_ml"] == 0:
            out.append((2, r, "target organ missing"))
        elif r["target_ml"] < thr:
            out.append((3, r, f"small target volume ({r['target_ml']:.1f} ml < {thr:.1f} ml)"))
        elif r["parts_found"] < n_parts:
            miss = [TOTAL[i] for i in TARGET[ds][1] if r[f"ml_{TOTAL[i]}"] == 0]
            out.append((4, r, f"missing lobe(s): {', '.join(miss)}"))
    out.sort(key=lambda t: (t[0], t[1]["target_ml"]))
    return out, thr


def failed_in_log():
    if not LOG.exists():
        return []
    pat = re.compile(r"\] (\S+) \[\d+/\d+\] (\S+) FAIL (.*?) [\d.]+s \|")
    seen = {}
    for line in LOG.read_text(errors="replace").splitlines():
        if m := pat.search(line):
            seen[(m.group(1), m.group(2))] = m.group(3)
    return [(d, c, e) for (d, c), e in seen.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    jobs = [(ds, str(p)) for ds in TARGET for p in sorted((OUT / ds).glob("*.nii.gz"))
            if not p.name.endswith(".partial.nii.gz")]
    partials = [p for ds in TARGET for p in (OUT / ds).glob("*.partial.nii.gz")]
    jobs.sort(key=lambda j: -Path(j[1]).stat().st_size)  # biggest first for load balance
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(scan_one, jobs, chunksize=1))
    rows.sort(key=lambda r: (r["dataset"], r["case"]))

    keys = ["dataset", "case", "bytes", "error", "shape", "n_labels", "fg_ml", "target_ml", "parts_found"]
    keys += sorted({k for r in rows for k in r if k.startswith("ml_")})
    with open(QC_DIR / "qc_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)

    fails = failed_in_log()
    summ, details = [], []
    for ds, (tname, ids) in TARGET.items():
        R = [r for r in rows if r["dataset"] == ds]
        disk = sum(r["bytes"] for r in R)
        unread = [r for r in R if r["error"].startswith("unreadable")]
        empty = [r for r in R if not r["error"] and r["fg_ml"] == 0]
        good = [r for r in R if not r["error"]]
        det = [r for r in good if r["target_ml"] > 0]
        v = np.array([r["target_ml"] for r in det]) if det else np.array([0.0])
        anom, thr = flag(R, ds)
        summ.append(dict(ds=ds, organ=tname, n=len(R), exp=N_EXPECTED[ds], disk=human(disk), unread=len(unread),
                         empty=len(empty), det=f"{len(det)}/{len(good)} ({100 * len(det) / max(len(good), 1):.1f}%)",
                         med=f"{np.median(v):.0f}", iqr=f"{np.percentile(v, 25):.0f}–{np.percentile(v, 75):.0f}",
                         rng=f"{v.min():.1f}–{v.max():.0f}", anom=len(anom)))
        d = [f"## {ds} — target: {tname}", "",
             f"- Label IDs (from `class_map['total']`): " + ", ".join(f"{i}={TOTAL[i]}" for i in ids),
             f"- Masks found: {len(R)} / {N_EXPECTED[ds]} expected; disk usage {human(disk)} "
             f"(mean {human(disk / max(len(R), 1))} per mask)",
             f"- Unreadable: {len(unread)}; empty: {len(empty)}; other errors: "
             f"{sum(1 for r in R if r['error'] and not r['error'].startswith('unreadable'))}",
             f"- Target detected: {len(det)}/{len(good)}; volume (ml) mean {v.mean():.1f} ± {v.std():.1f}, "
             f"p5 {np.percentile(v, 5):.1f}, median {np.median(v):.1f}, p95 {np.percentile(v, 95):.1f}, "
             f"min {v.min():.1f}, max {v.max():.1f}",
             f"- Small-volume threshold: < {SMALL_FRAC:.0%} of median = {thr:.1f} ml"]
        if ds == "MosMedData":
            d.append(f"- Scans with all 5 lobes present: {sum(r['parts_found'] == 5 for r in good)}/{len(good)}")
            for i in ids:
                lv = np.array([r[f"ml_{TOTAL[i]}"] for r in good])
                d.append(f"  - {TOTAL[i]}: present in {(lv > 0).sum()}, median {np.median(lv[lv > 0]) if (lv > 0).any() else 0:.0f} ml")
        lf = [f for f in fails if f[0] == ds]
        d.append(f"- Failed in overnight run (no mask): {len(lf)}" + "".join(f"\n  - `{c}`: {e}" for _, c, e in lf))
        d += ["", f"### Anomalies: {len(anom)} total (top 10 shown, most severe first)", "",
              "| # | case | target ml | parts | labels | issue |", "|---|---|---|---|---|---|"]
        for k, (_, r, why) in enumerate(anom[:10], 1):
            d.append(f"| {k} | {r['case']} | {r['target_ml']:.1f} | {r['parts_found']}/{len(ids)} | {r['n_labels']} | {why} |")
        if not anom:
            d.append("| – | none | | | | |")
        details += d + [""]

    hdr = ["Dataset", "Target", "Masks", "Disk", "Unread", "Empty", "Detected", "Median ml", "IQR ml", "Range ml", "Anomalies"]
    tbl = [[s["ds"], s["organ"], f"{s['n']}/{s['exp']}", s["disk"], s["unread"], s["empty"], s["det"], s["med"],
            s["iqr"], s["rng"], s["anom"]] for s in summ]
    w = [max(len(str(x)) for x in col) for col in zip(hdr, *tbl)]
    line = lambda r: "  ".join(str(x).ljust(n) for x, n in zip(r, w))
    print("\n" + line(hdr) + "\n" + "  ".join("-" * n for n in w))
    for r in tbl:
        print(line(r))
    for ds in TARGET:
        anom, _ = flag([r for r in rows if r["dataset"] == ds], ds)
        print(f"\n{ds} anomalies (top 10 of {len(anom)}):")
        for _, r, why in anom[:10]:
            print(f"  {r['case']:<16} {r['target_ml']:>8.1f} ml  {why}")
    if partials:
        print(f"\nWARNING: {len(partials)} leftover *.partial.nii.gz files")
    print(f"\nScanned {len(rows)} masks in {time.time() - t0:.1f}s with {a.workers} workers")

    md = ["# TotalSegmentator overnight QC report", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `qc_check.py` (read-only scan of {len(rows)} masks, "
          f"{time.time() - t0:.0f}s). Per-mask numbers: `qc_stats.csv`.", "",
          "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in tbl]
    md += ["", f"Leftover `*.partial.nii.gz` files: {len(partials)}", ""] + details
    (QC_DIR / "qc_report.md").write_text("\n".join(md))
    print(f"Report: {QC_DIR / 'qc_report.md'}")


if __name__ == "__main__":
    main()
