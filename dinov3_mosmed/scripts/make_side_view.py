"""Side / front view of the axial slicing for the walkthrough study (companion to figures/slice_walkthrough.png).

Run (from dinov3_mosmed/):  python scripts/make_side_view.py [--study study_0292]
Output: figures/slice_side_view.png

Sagittal and coronal planes pass through the centroid of the largest 3D lesion (radiologist mask, 26-connected).
Panels use true physical proportions (voxel spacing) and share one vertical axis = axial slice index z,
so every horizontal band in the sagittal / coronal views is exactly one slice in the right-hand strip.
Display: superior at top; sagittal anterior on the left; coronal in radiological convention (patient right on left).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage

import make_slice_example as mse
import prepare_data as pdp

BASE_DIR = Path(__file__).resolve().parent.parent  # dinov3_mosmed/ (scripts live in dinov3_mosmed/scripts/)
SPLITS_DIR = BASE_DIR / "splits"            # train/CV + held-out study lists, slice table
RESULTS_DIR = BASE_DIR / "results"          # summary tables / held-out results
OOF_DIR = RESULTS_DIR / "oof_preds"         # out-of-fold slice predictions per experiment
FIG_DIR = BASE_DIR / "figures"
OUT = BASE_DIR                              # root: gitignored cache_slices/, checkpoints/, *.npz, logs
COLORS = {"dropped": "#7a808c", "clean": "#3ecf6e", "excluded": "#f5a524", "pathology": "#ef4444"}
LABELS = {"dropped": f"Dropped (lung < {pdp.MIN_LUNG_PX} px)", "clean": "Clean lung (label 0)",
          "excluded": "Excluded (1-49 lesion px)", "pathology": "Pathology (label 1, >= 50 px)"}
BG, PANEL, FG, SUB = "#0f1115", "#171a21", "#e6e6e6", "#aab2bf"
MARGIN_MM = 25  # horizontal crop margin around the lungs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="study_0292")
    args = ap.parse_args()
    S = mse.load_study(args.study)
    st = pd.read_csv(SPLITS_DIR / "train_cv_studies.csv").set_index("study_id")
    dx, dy, dz = (float(v) for v in nib.load(st.loc[args.study, "ct_path"]).header.get_zooms()[:3])
    win, lung, path, cat, prob = S["win"], S["lung"], S["path"], S["cat"], S["prob"]
    nx, ny, nz = win.shape

    # ---- planes through the largest 3D lesion
    lab, n = ndimage.label(path, structure=np.ones((3, 3, 3)))
    sizes = ndimage.sum(path, lab, range(1, n + 1))
    k = 1 + int(np.argmax(sizes))
    cx, cy, cz = (int(round(c)) for c in ndimage.center_of_mass(lab == k))
    zs_les = np.where((lab == k).any((0, 1)))[0]
    side = "patient left" if cx > nx / 2 else "patient right"

    # ---- 2D planes, rows = z (origin lower => z=0 at bottom), physical extents in mm
    lung_xy = lung.any(2)
    xs, ys = np.where(lung_xy.any(1))[0], np.where(lung_xy.any(0))[0]
    m_x, m_y = int(MARGIN_MM / dx), int(MARGIN_MM / dy)
    x0, x1 = max(0, xs[0] - m_x), min(nx, xs[-1] + 1 + m_x)
    y0, y1 = max(0, ys[0] - m_y), min(ny, ys[-1] + 1 + m_y)

    def sag(a):  # (z, y) with anterior on the left
        return a[cx, y0:y1, :].T[:, ::-1]

    def cor(a):  # (z, x), x increasing = patient left -> image right (radiological view)
        return a[x0:x1, cy, :].T

    views = [("Sagittal (side view)", sag, (y1 - y0) * dy, f"x = {cx} ({side}, through largest lesion)", ("A", "P")),
             ("Coronal (front view)", cor, (x1 - x0) * dx, f"y = {cy} (through largest lesion)", ("R", "L"))]

    # ---- figure with exact physical scaling: same height (nz * dz mm) for both image panels
    H_IN = 11.0
    s = H_IN / (nz * dz)  # inches per mm
    w_sag, w_cor, w_strip = views[0][2] * s, views[1][2] * s, 4.6
    L, GAP, R, B, T = 0.9, 0.35, 0.35, 1.15, 1.75
    W = L + w_sag + GAP + w_cor + GAP + 0.3 + w_strip + R
    Hf = B + H_IN + T
    plt.rcParams.update({"font.size": 12, "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                         "axes.edgecolor": "#3a3f4b", "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W, Hf), facecolor=BG)
    ylim = (-0.5, nz - 0.5)
    left = L
    axes = []
    for title, fn, wmm, sub, (lo, hi) in views:
        w = wmm * s
        ax = fig.add_axes([left / W, B / Hf, w / W, H_IN / Hf])
        left += w + GAP
        ext = (0, wmm, -0.5, nz - 0.5)
        ax.imshow(fn(win), cmap="gray", vmin=0, vmax=1, origin="lower", extent=ext, interpolation="bilinear")
        pm = fn(path).astype(float)
        red = np.zeros(pm.shape + (4,))
        red[..., 0], red[..., 1], red[..., 2], red[..., 3] = 1.0, 0.23, 0.23, 0.45 * pm
        ax.imshow(red, origin="lower", extent=ext, interpolation="nearest")
        if pm.any():
            ax.contour(pm, levels=[0.5], colors="#ff3b3b", linewidths=1.3, origin="lower", extent=ext)
        lm = fn(lung).astype(float)
        if lm.any():
            ax.contour(lm, levels=[0.5], colors="#22d3ee", linewidths=0.9, origin="lower", extent=ext)
        for zb in np.arange(nz + 1) - 0.5:  # every axial slice boundary
            ax.axhline(zb, color="white", lw=0.45, ls=(0, (3, 3)), alpha=0.35)
        band = 0.035 * wmm
        for z in range(nz):
            ax.add_patch(Rectangle((0, z - 0.5), band, 1, color=COLORS[cat[z]], lw=0, zorder=5))
        ax.set_xlim(0, wmm)
        ax.set_ylim(*ylim)
        ax.set_aspect(dz)  # after every imshow (imshow resets aspect): 1 z unit = dz mm, 1 x unit = 1 mm
        ax.set_xticks([])
        ax.text(0.06, 0.985, lo, transform=ax.transAxes, color=SUB, fontsize=13, fontweight="bold", va="top")
        ax.text(0.97, 0.985, hi, transform=ax.transAxes, color=SUB, fontsize=13, fontweight="bold", va="top", ha="right")
        ax.set_title(f"{title}\n{sub}", color="white", fontsize=13.5, fontweight="bold", pad=8)
        sx = wmm - 62  # 50 mm scale bar, bottom-right on a dark backing
        ax.add_patch(Rectangle((sx - 6, -0.35), 62, 2.2, color=BG, alpha=0.75, lw=0, zorder=6))
        ax.plot([sx, sx + 50], [0.3, 0.3], color="white", lw=3, zorder=7)
        ax.text(sx + 25, 0.75, "50 mm", ha="center", va="bottom", fontsize=10.5, color="white", zorder=7)
        axes.append(ax)
    axes[0].set_ylabel("axial slice index z   (8 mm per slice;  head ↑   abdomen ↓)", fontsize=12.5)
    axes[1].tick_params(labelleft=False)

    # ---- right panel: category strip + p(z)
    ax = fig.add_axes([(left + 0.3) / W, B / Hf, w_strip / W, H_IN / Hf])
    ax.set_facecolor(PANEL)
    for z in range(nz):
        ax.add_patch(Rectangle((-0.30, z - 0.45), 0.22, 0.9, color=COLORS[cat[z]], lw=0))
    pz = prob.sort_index()
    ax.barh(pz.index, pz.values, height=0.7, color="#5b6b8c", alpha=0.55, zorder=2)
    ax.plot(pz.values, pz.index, color="white", lw=2, marker="o", ms=4, zorder=3)
    top2 = prob.nlargest(2)
    ax.scatter(top2.values, top2.index, marker="*", s=380, color="#ffd60a", edgecolor="black", zorder=4)
    for z, p in top2.items():
        ax.text(p - 0.04, z, f"z={z}", ha="right", va="center", fontsize=10.5, color="#ffd60a", fontweight="bold", zorder=4)
    for z in range(nz):
        if z not in prob.index:
            ax.text(0.02, z, "not scored", va="center", fontsize=8.5, color=SUB, alpha=0.8)
    for zb in np.arange(nz + 1) - 0.5:
        ax.axhline(zb, color="white", lw=0.45, ls=(0, (3, 3)), alpha=0.2)
    ax.axvline(0, color="#3a3f4b", lw=1)
    ax.set_xlim(-0.34, 1.08)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("E7_ls OOF slice probability p(z)")
    ax.tick_params(labelleft=False, labelright=True, right=True)
    ax.set_title(f"Slice categories + E7_ls p(z)\nscan score = Top-2 mean = {top2.mean():.3f}", color="white",
                 fontsize=13.5, fontweight="bold", pad=8)

    # ---- legend + header
    counts = pd.Series(cat).value_counts()
    handles = [Patch(color=COLORS[c], label=f"{LABELS[c]}  [{counts.get(c, 0)}]") for c in COLORS]
    handles += [Line2D([], [], color="#22d3ee", lw=1.5, label="TotalSegmentator lung"),
                Patch(facecolor=(1, 0.23, 0.23, 0.45), edgecolor="#ff3b3b", label="Radiologist lesion mask"),
                Line2D([], [], color="#ffd60a", marker="*", ms=15, lw=0, markeredgecolor="black", label="Top-2 slices")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11, facecolor=PANEL, edgecolor="#3a3f4b",
                     bbox_to_anchor=(0.5, 0.005), columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(FG)
    fig.text(0.5, 1 - 0.32 / Hf, f"How a CT volume is cut into axial slices: {args.study} (CT-1), side and front views",
             ha="center", va="top", fontsize=17, fontweight="bold", color="white")
    fig.text(0.5, 1 - 0.75 / Hf, f"True proportions (voxel {dx:.2f} × {dy:.2f} × {dz:.0f} mm) · each dashed band = one "
             f"8 mm axial slice · largest lesion spans z={zs_les.min()}-{zs_les.max()} ({int(sizes.max())} voxels)",
             ha="center", va="top", fontsize=11.5, color=SUB)
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "slice_side_view.png", dpi=150, facecolor=BG)
    plt.close(fig)

    clean_z = np.where(cat == "clean")[0]
    above = [z for z in clean_z if z > zs_les.max() and lung[cx, :, z].any()]
    below = [z for z in clean_z if z < zs_les.min() and lung[cx, :, z].any()]
    print(f"{args.study}: largest lesion {int(sizes.max())} vox (of {n} blobs), centroid x={cx} ({side}), y={cy}, z={cz}; "
          f"spans z={zs_les.min()}-{zs_les.max()} | clean lung slices in sagittal plane: {len(below)} below, {len(above)} above")
    print(f"planes: sagittal x={cx}, coronal y={cy} | spacing {dx:.3f} x {dy:.3f} x {dz:.1f} mm | sagittal aspect dz/dy = "
          f"{dz / dy:.2f}, coronal dz/dx = {dz / dx:.2f} | figure {W:.1f} x {Hf:.1f} in @150 dpi")


if __name__ == "__main__":
    main()
