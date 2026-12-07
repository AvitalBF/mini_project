"""Presentation figures: every TotalSegmentator organ overlaid on Axial | Coronal | Sagittal CT views.

CT and mask are reoriented to canonical RAS; panels use true physical voxel spacing. Display convention:
axial/coronal radiological (patient right on image left), sagittal anterior on the left; superior / anterior up.
Run:  python scripts/all_organs_figure.py
"""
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
from totalsegmentator.map_to_binary import class_map  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = Path("/workspace/totalseg_outputs")
PREV = OUT / "qc_previews"
TOTAL = class_map["total"]
NAME2ID = {v: k for k, v in TOTAL.items()}
LEGEND_MAX = 25
MARGIN_MM = 20  # crop each view to the segmented body + this margin (drops air / scanner table)
PANEL_H_IN = 6.0


def palette(n):
    """n distinct colours: tab10 first (largest organs), then golden-ratio hues with alternating brightness."""
    import colorsys
    cols = [c for i, c in enumerate(plt.get_cmap("tab10").colors) if i != 7]  # drop grey
    k = 0
    while len(cols) < n:
        h = (0.11 + k * 0.618034) % 1.0
        s_, v = (0.85, 0.95) if k % 2 == 0 else (0.55, 0.80)
        cols.append(colorsys.hsv_to_rgb(h, s_, v))
        k += 1
    return cols[:n]


CASES = [
    dict(ds="PANORAMA", case="101606_00001", center="pancreas", window=(-150, 250),
         out=PREV / "all_organs_panorama.png"),
    dict(ds="MosMedData", case="study_0790", center="heart", window=(-1000, 400),
         out=PREV / "all_organs_mosmed.png"),
]


def load_ct(ds, case):
    """Return the CT as an in-memory Nifti1Image (any temp unpacked file is deleted before returning)."""
    if ds == "MosMedData":
        src = next(Path("/workspace/mosmed_full_data").rglob(f"{case}.nii.gz"))
        img = nib.load(str(src))
        return nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine), src
    sys.path.insert(0, str(REPO / "src"))
    from spectre_benchmark.datasets import Panorama

    pano, tmp = Panorama(), Path(tempfile.mkdtemp(prefix="all_organs_", dir="/tmp"))
    try:
        src = pano.materialize(SimpleNamespace(source=case), tmp)
        img = nib.load(str(src))
        data = np.asarray(img.dataobj, dtype=np.float32)  # fully decoded into RAM
        return nib.Nifti1Image(data, img.affine), f"NAS zip member {case}_0000.nii.gz"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        pano.close()
        assert not tmp.exists()


def views(vol, c):
    """2-D display arrays (rows top->bottom, cols left->right) for a RAS volume at voxel centre c."""
    x, y, z = c
    ax = np.flipud(vol[::-1, :, z].T)   # rows: A->P, cols: patient R->L (radiological)
    co = np.flipud(vol[::-1, y, :].T)   # rows: S->I, cols: R->L
    sa = np.flipud(vol[x, ::-1, :].T)   # rows: S->I, cols: A->P
    return ax, co, sa


def main():
    for cfg in CASES:
        ds, case = cfg["ds"], cfg["case"]
        ct_img, src = load_ct(ds, case)
        m_img = nib.load(str(OUT / ds / f"{case}.nii.gz"))
        assert ct_img.shape == m_img.shape and np.allclose(ct_img.affine, m_img.affine, atol=1e-3), "CT/mask mismatch"
        ct_c, m_c = nib.as_closest_canonical(ct_img), nib.as_closest_canonical(m_img)
        assert nib.aff2axcodes(ct_c.affine) == ("R", "A", "S")
        ct = np.asarray(ct_c.dataobj, dtype=np.float32)
        m = np.asanyarray(m_c.dataobj).astype(np.uint8)
        sx, sy, sz = (float(v) for v in m_c.header.get_zooms()[:3])

        vox_ml = sx * sy * sz / 1000
        cnt = np.bincount(m.ravel(), minlength=max(TOTAL) + 1)
        present = [i for i in np.nonzero(cnt)[0] if i != 0]
        print(f"\n=== {ds} {case}: {len(present)} organs detected in 3D  (CT: {src}) ===")
        print(f"shape {m.shape}, spacing {sx:.3f} x {sy:.3f} x {sz:.3f} mm (RAS)")
        for i in sorted(present, key=lambda i: -cnt[i]):
            print(f"  {i:>3}  {TOTAL[i]:<32} {cnt[i] * vox_ml:9.1f} ml")

        cid = NAME2ID[cfg["center"]]
        c = tuple(int(round(v)) for v in np.argwhere(m == cid).mean(0))
        cts, ms = views(ct, c), views(m, c)
        sp = [(sy, sx), (sz, sx), (sz, sy)]  # (row, col) spacing of each panel
        crops = []
        for a_ct, a_m, s_ in zip(cts, ms, sp):
            rr, cc = np.nonzero(a_m)
            mr, mc = int(MARGIN_MM / s_[0]), int(MARGIN_MM / s_[1])
            r0, r1 = max(rr.min() - mr, 0), min(rr.max() + mr + 1, a_m.shape[0])
            c0, c1 = max(cc.min() - mc, 0), min(cc.max() + mc + 1, a_m.shape[1])
            crops.append((a_ct[r0:r1, c0:c1], a_m[r0:r1, c0:c1]))
        phys = [(a.shape[1] * s_[1], a.shape[0] * s_[0]) for (a, _), s_ in zip(crops, sp)]

        area = np.zeros(len(cnt))
        for _, a in crops:
            area += np.bincount(a.ravel(), minlength=len(cnt))[:len(cnt)]
        visible = sorted((i for i in np.nonzero(area)[0] if i != 0), key=lambda i: -area[i])
        color = dict(zip(visible, palette(len(visible))))
        lut = np.zeros(len(cnt), np.int32)
        for k, i in enumerate(visible, 1):
            lut[i] = k
        cmap = ListedColormap([(0, 0, 0, 0)] + [color[i] for i in visible])

        ratios = [w / h for w, h in phys]
        ph = PANEL_H_IN
        if ph * sum(ratios) > 21:
            ph = 21 / sum(ratios)
        gap, side = 0.25, 0.2
        fw = ph * sum(ratios) + gap * 2 + 2 * side
        top_in, ptitle_in, leg_in = 1.05, 0.45, 2.1
        fh = top_in + ptitle_in + ph + leg_in
        fig = plt.figure(figsize=(max(fw, 15), fh), facecolor="white")
        fw_eff = max(fw, 15)
        x = (fw_eff - fw) / 2 + side
        lo, hi = cfg["window"]
        titles = [f"Axial (z = {c[2] + 1}/{m.shape[2]})", f"Coronal (y = {c[1] + 1}/{m.shape[1]})",
                  f"Sagittal (x = {c[0] + 1}/{m.shape[0]})"]
        marks = [("R", "L", "A", "P"), ("R", "L", "S", "I"), ("A", "P", "S", "I")]
        import matplotlib.patheffects as pe
        for (a_ct, a_m), s_, t, mk, r in zip(crops, sp, titles, marks, ratios):
            w_in = ph * r
            axh = fig.add_axes([x / fw_eff, leg_in / fh, w_in / fw_eff, ph / fh])
            x += w_in + gap
            asp = s_[0] / s_[1]
            axh.imshow(a_ct, cmap="gray", vmin=lo, vmax=hi, aspect=asp, interpolation="bilinear")
            lab = lut[a_m]
            axh.imshow(np.ma.masked_equal(lab, 0), cmap=cmap, vmin=0, vmax=len(visible), alpha=0.5,
                       aspect=asp, interpolation="nearest")
            axh.contour(lab, levels=np.arange(0.5, len(visible) + 1), colors="white", linewidths=0.3, alpha=0.6)
            kw = dict(color="yellow", fontsize=12, fontweight="bold", transform=axh.transAxes,
                      path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
            axh.text(0.015, 0.5, mk[0], ha="left", va="center", **kw)
            axh.text(0.985, 0.5, mk[1], ha="right", va="center", **kw)
            axh.text(0.5, 0.985, mk[2], ha="center", va="top", **kw)
            axh.text(0.5, 0.015, mk[3], ha="center", va="bottom", **kw)
            axh.set_title(t, fontsize=13)
            axh.set_axis_off()

        fig.suptitle(f"{ds} · {case} — TotalSegmentator (total, --fast): {len(present)} organs detected in 3D\n"
                     f"{len(visible)} visible in these slices · centred on {cfg['center'].replace('_', ' ')} · "
                     f"window [{lo}, {hi}] HU", fontsize=15, y=1 - 0.12 / fh, va="top")
        shown = visible[:LEGEND_MAX]
        handles = [Patch(facecolor=color[i], edgecolor="none", alpha=0.8, label=TOTAL[i].replace("_", " "))
                   for i in shown]
        leg_title = "Visible organs, sorted by area in these slices"
        if len(visible) > LEGEND_MAX:
            leg_title += f" (top {LEGEND_MAX} of {len(visible)})"
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=11, title=leg_title,
                   title_fontsize=12, bbox_to_anchor=(0.5, 0.1 / fh), handlelength=1.6, columnspacing=1.6)
        fig.savefig(cfg["out"], dpi=250)
        plt.close(fig)
        print(f"visible in slices: {len(visible)} -> {cfg['out']}")
    left = list(Path("/tmp").glob("all_organs_*"))
    print(f"\nleftover /tmp/all_organs_* : {len(left)}")


if __name__ == "__main__":
    main()
