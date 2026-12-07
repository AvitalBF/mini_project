"""Visual QC overlays for the overnight TotalSegmentator outputs (run after qc_check.py; reads qc_stats.csv).

Per dataset: 4 random normal scans + 2 lowest non-zero target-volume scans. For each, the axial slice with the
largest target area is shown as CT | CT + mask. Original CTs are read-only: MosMedData from local disk, PANORAMA
streamed out of the NAS zips into a private /tmp dir that is deleted as soon as the slice is in memory.
Run:  python scripts/qc_previews.py
"""
import csv
import random
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_check import OUT, QC_DIR, REPO, MOSMED_SRC, TARGET, TOTAL, flag  # noqa: E402

PREV = OUT / "qc_previews"
WINDOW = {"MosMedData": (-600, 1500), "PANORAMA": (50, 400)}  # (level, width)
CROP_MM = {"MosMedData": None, "PANORAMA": 180}  # pancreas is small: zoom to a 180 mm box around it
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4"]
SHEET = {"MosMedData": "mosmed_preview.png", "PANORAMA": "panorama_preview.png"}


def load_rows():
    with open(QC_DIR / "qc_stats.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("fg_ml", "target_ml"):
            r[k] = float(r[k])
        r["parts_found"] = int(r["parts_found"])
        for k in [k for k in r if k.startswith("ml_")]:
            r[k] = float(r[k]) if r[k] else 0.0
    return rows


def pick(rows, ds, seed=0):
    R = [r for r in rows if r["dataset"] == ds]
    anom, _ = flag(R, ds)
    bad = {r["case"] for _, r, _ in anom}
    edge = sorted((r for r in R if not r["error"] and r["target_ml"] > 0), key=lambda r: r["target_ml"])[:2]
    normal = [r for r in R if r["case"] not in bad and r not in edge and not r["error"]]
    chosen = [(r, "random") for r in random.Random(seed).sample(normal, 4)]
    return chosen + [(r, "lowest volume") for r in edge]


def axial_slice(img_mask, ids):
    """Return (axial axis, slice index, 2-D orientation fn, pixel spacing) for the max-target-area slice."""
    ornt = nib.orientations.io_orientation(img_mask.affine)
    ax = int(np.where(ornt[:, 0] == 2)[0][0])
    m = np.asanyarray(img_mask.dataobj)
    other = tuple(i for i in range(3) if i != ax)
    area = np.isin(m, ids).sum(axis=other)
    k = int(area.argmax())
    a, b = other
    zooms = img_mask.header.get_zooms()[:3]

    def orient(s):  # s indexed (a, b) -> radiological display (anterior up, patient right on image left)
        if ornt[a, 0] != 0:  # make first axis L->R
            s = s.T
            fa, fb = ornt[b, 1], ornt[a, 1]
        else:
            fa, fb = ornt[a, 1], ornt[b, 1]
        if fa < 0:
            s = s[::-1]
        if fb < 0:
            s = s[:, ::-1]
        return np.fliplr(np.rot90(s))  # rows: A at top; cols: R on the left

    sp = (zooms[b], zooms[a]) if ornt[a, 0] == 0 else (zooms[a], zooms[b])  # (row, col) spacing after orient
    return ax, k, orient, sp, m


def take(arr, ax, k):
    return np.take(arr, k, axis=ax)


def load_case(ds, r, pano):
    ids = TARGET[ds][1]
    mimg = nib.load(str(OUT / ds / f"{r['case']}.nii.gz"))
    ax, k, orient, sp, m = axial_slice(mimg, ids)
    mask2d = orient(take(m, ax, k))
    del m
    tmp = None
    try:
        if ds == "MosMedData":
            src = next(MOSMED_SRC.glob(f"CT-*/{r['case']}.nii.gz"))
        else:
            tmp = Path(tempfile.mkdtemp(prefix="qc_preview_", dir="/tmp"))
            src = pano.materialize(SimpleNamespace(source=r["case"]), tmp)
        cimg = nib.load(str(src))
        assert cimg.shape[:3] == mimg.shape[:3], (cimg.shape, mimg.shape)
        sl = [slice(None)] * 3
        sl[ax] = k
        ct2d = orient(np.asarray(cimg.dataobj[tuple(sl)], dtype=np.float32))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    n_sl = mimg.shape[ax]
    return dict(ct=ct2d, mask=mask2d, sp=sp, k=k, n=n_sl)


def crop(d, ds, ids):
    if CROP_MM[ds] is None:
        return d["ct"], d["mask"]
    yy, xx = np.nonzero(np.isin(d["mask"], ids))
    cy, cx = int(yy.mean()), int(xx.mean())
    hy, hx = int(CROP_MM[ds] / 2 / d["sp"][0]), int(CROP_MM[ds] / 2 / d["sp"][1])
    y0, x0 = max(cy - hy, 0), max(cx - hx, 0)
    return d["ct"][y0:cy + hy, x0:cx + hx], d["mask"][y0:cy + hy, x0:cx + hx]


def draw(axh, ds, ct, mask, sp, overlay):
    lvl, wid = WINDOW[ds]
    ids = TARGET[ds][1]
    aspect = sp[0] / sp[1]
    axh.imshow(ct, cmap="gray", vmin=lvl - wid / 2, vmax=lvl + wid / 2, aspect=aspect, interpolation="bilinear")
    if overlay:
        lab = np.zeros(mask.shape, np.uint8)
        for j, i in enumerate(ids, 1):
            lab[mask == i] = j
        cmap = ListedColormap(["none"] + COLORS[:len(ids)])
        axh.imshow(np.ma.masked_equal(lab, 0), cmap=cmap, vmin=0, vmax=len(ids), alpha=0.45, aspect=aspect,
                   interpolation="nearest")
        for j in range(1, len(ids) + 1):
            if (lab == j).any():
                axh.contour(lab == j, levels=[0.5], colors=[COLORS[j - 1]], linewidths=0.8)
    axh.set_axis_off()


def title(ds, r, d, why):
    tname = TARGET[ds][0]
    return f"{r['case']}  [{why}]\n{tname}: {r['target_ml']:.1f} ml  ·  axial slice {d['k'] + 1}/{d['n']}"


def main():
    PREV.mkdir(exist_ok=True)
    rows = load_rows()
    pano = None
    try:
        for ds in TARGET:
            ids = TARGET[ds][1]
            if ds == "PANORAMA":
                sys.path.insert(0, str(REPO / "src"))
                from spectre_benchmark.datasets import Panorama
                pano = Panorama()
            samples = pick(rows, ds)
            loaded = []
            for r, why in samples:
                d = load_case(ds, r, pano)
                ct, mask = crop(d, ds, ids)
                fig, axs = plt.subplots(1, 2, figsize=(10, 5.4), facecolor="white")
                draw(axs[0], ds, ct, mask, d["sp"], False)
                draw(axs[1], ds, ct, mask, d["sp"], True)
                axs[0].set_title("CT", fontsize=10)
                axs[1].set_title("CT + TotalSegmentator mask", fontsize=10)
                fig.suptitle(f"{ds} · " + title(ds, r, d, why), fontsize=11)
                fig.tight_layout()
                out = PREV / f"{ds}_{r['case']}.png"
                fig.savefig(out, dpi=110)
                plt.close(fig)
                loaded.append((r, why, d, ct, mask))
                print(f"{ds} {r['case']:<14} {why:<14} {r['target_ml']:8.1f} ml  slice {d['k']}  -> {out.name}")
            fig, axs = plt.subplots(2, 3, figsize=(15, 11.5), facecolor="white")
            for axh, (r, why, d, ct, mask) in zip(axs.ravel(), loaded):
                draw(axh, ds, ct, mask, d["sp"], True)
                axh.set_title(title(ds, r, d, why), fontsize=10)
            sub = " — pancreas crops are 180 mm boxes" if CROP_MM[ds] else ""
            fig.suptitle(f"{ds} — TotalSegmentator --fast QC: {TARGET[ds][0]}{sub}", fontsize=14)
            fig.legend(handles=[Patch(color=c, alpha=0.6, label=TOTAL[i]) for c, i in zip(COLORS, ids)],
                       loc="lower center", ncol=len(ids), frameon=False, fontsize=10)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.05, wspace=0.06, hspace=0.18)
            fig.savefig(PREV / SHEET[ds], dpi=110)
            plt.close(fig)
            print(f"contact sheet -> {PREV / SHEET[ds]}")
    finally:
        if pano is not None:
            pano.close()
    left = list(Path("/tmp").glob("qc_preview_*"))
    print(f"leftover /tmp/qc_preview_* dirs: {len(left)}")


if __name__ == "__main__":
    main()
