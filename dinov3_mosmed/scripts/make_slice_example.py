"""Visual walkthrough of slice filtering / labelling / scan scoring for one masked CT-1 study.

Run (from dinov3_mosmed/):  python scripts/make_slice_example.py [--study study_0292]
Output: figures/slice_walkthrough.png

Default study chosen by scanning the 50 masked CV studies for one that has every category (>=1 dropped, >=2 clean,
>=1 excluded 1-49 px, >=4 positive incl. >=2 with 200-1500 lesion px) and whose E7_ls OOF top-2 slices are both
positive, ranked by within-scan slice AUC. study_0292 (fold 4) is the top match: a best-case illustration
(within-scan AUC 1.0 vs 0.868 mean over the 50 masked scans), not a typical one.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

import prepare_data as pdp

BASE_DIR = Path(__file__).resolve().parent.parent  # dinov3_mosmed/ (scripts live in dinov3_mosmed/scripts/)
SPLITS_DIR = BASE_DIR / "splits"            # train/CV + held-out study lists, slice table
RESULTS_DIR = BASE_DIR / "results"          # summary tables / held-out results
OOF_DIR = RESULTS_DIR / "oof_preds"         # out-of-fold slice predictions per experiment
FIG_DIR = BASE_DIR / "figures"
OUT = BASE_DIR                              # root: gitignored cache_slices/, checkpoints/, *.npz, logs
CAT_COLORS = {"dropped": "#5c6370", "clean": "#3fa7d6", "excluded": "#f4b942", "pathology": "#e5484d"}
CAT_LABELS = {"dropped": f"Dropped (lung < {pdp.MIN_LUNG_PX} px: neck/abdomen tips)",
              "clean": "Clean lung (label 0, 0 lesion px)",
              "excluded": "Excluded borderline (1-49 lesion px)",
              "pathology": "Pathology (label 1, >= 50 lesion px)"}
BG, PANEL, FG = "#0f1115", "#171a21", "#e6e6e6"


def load_study(sid):
    st = pd.read_csv(SPLITS_DIR / "train_cv_studies.csv").set_index("study_id")
    r = st.loc[sid]
    assert r.source_group == "masked_ct1", "pick a masked CT-1 study"
    ct_img = nib.load(r.ct_path)
    lung = np.isin(np.asanyarray(nib.load(pdp.TS_DIR / f"{sid}.nii.gz").dataobj), pdp.LUNG_IDS)
    path = np.asanyarray(nib.load(r.mask_path).dataobj) > 0
    ct = ct_img.get_fdata(dtype=np.float32)
    win = (np.clip(ct, pdp.HU_MIN, pdp.HU_MAX) - pdp.HU_MIN) / (pdp.HU_MAX - pdp.HU_MIN)
    lung_px, path_px = lung.sum((0, 1)), path.sum((0, 1))
    cat = np.where(lung_px < pdp.MIN_LUNG_PX, "dropped",
                   np.where(path_px == 0, "clean",
                            np.where(path_px < pdp.MIN_POS_PATH_PX, "excluded", "pathology")))
    box_v = pdp.box_to_view(pdp.roi_box(lung.any(2)), ct_img.shape[1])
    oof = pd.read_csv(OOF_DIR / "E7_ls_oof_preds.csv")
    oof = oof[oof.study_id == sid].set_index("z_idx").prob
    return dict(sid=sid, fold=int(r.fold), win=win, lung=lung, path=path, lung_px=lung_px, path_px=path_px, cat=cat,
                box_v=box_v, prob=oof)


def tile(S, z):
    img = pdp.crop_resize(pdp.to_view(S["win"][:, :, z]), S["box_v"], Image.BILINEAR)
    img = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)  # exactly what the model sees (before ImageNet norm)
    lm = pdp.crop_resize(pdp.to_view(S["lung"][:, :, z].astype(np.float32)), S["box_v"], Image.NEAREST) > 0.5
    pm = pdp.crop_resize(pdp.to_view(S["path"][:, :, z].astype(np.float32)), S["box_v"], Image.NEAREST) > 0.5
    return img, lm, pm


def p_str(S, z):
    return f"E7_ls p={S['prob'][z]:.2f}" if z in S["prob"].index else "not scored"


def show(ax, S, z, lung_c=True, path_c=True, title=None, tag=None, zoom=None):
    img, lm, pm = tile(S, z)
    if zoom and pm.any():  # square window of `zoom` px (in the 256x256 model input) centred on the largest lesion
        from scipy import ndimage
        lab, n = ndimage.label(pm)
        rr, cc = np.where(lab == 1 + int(np.argmax(ndimage.sum(pm, lab, range(1, n + 1)))))  # largest lesion blob
        r0 = int(np.clip((rr.min() + rr.max()) / 2 - zoom / 2, 0, img.shape[0] - zoom))
        c0 = int(np.clip((cc.min() + cc.max()) / 2 - zoom / 2, 0, img.shape[1] - zoom))
        img, lm, pm = (a[r0:r0 + zoom, c0:c0 + zoom] for a in (img, lm, pm))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if lung_c and lm.any():
        ax.contour(lm, levels=[0.5], colors="#22d3ee", linewidths=0.8)
    if path_c and pm.any():
        ax.contour(pm, levels=[0.5], colors="#ff3b3b", linewidths=1.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(CAT_COLORS[S["cat"][z]])
        s.set_linewidth(3)
    if title:
        ax.set_title(title, color=FG, fontsize=11.5, pad=5)
    if tag:
        ax.text(0.03, 0.96, tag, transform=ax.transAxes, color="white", fontsize=12, fontweight="bold", va="top",
                bbox=dict(facecolor=CAT_COLORS[S["cat"][z]], edgecolor="none", pad=3, alpha=0.95))


def pick_tiles(S):
    z_all = np.arange(len(S["cat"]))
    cat, lpx, ppx = S["cat"], S["lung_px"], S["path_px"]
    dropped = z_all[(cat == "dropped") & (lpx > 0)]
    drop_z = int(dropped[np.argmax(lpx[dropped])])  # tip slice with the most (sub-threshold) lung
    clean = z_all[cat == "clean"]
    clean_z = [int(clean[np.argmax(lpx[clean])]), int(clean[np.argmin(np.abs(clean - np.median(z_all[cat != "dropped"])))])]
    if clean_z[0] == clean_z[1]:
        clean_z[1] = int(clean[0] if clean[0] != clean_z[0] else clean[-1])
    exc = z_all[cat == "excluded"]
    exc_z = int(exc[np.argmax(ppx[exc])])
    pos = z_all[cat == "pathology"]
    good = pos[(ppx[pos] >= 200) & (ppx[pos] <= 1500)]
    good = good if len(good) >= 4 else pos
    pos_z = [int(good[i]) for i in np.unique(np.linspace(0, len(good) - 1, 4).round().astype(int))]
    best2 = [int(z) for z in sorted(good, key=lambda z: (-(S["prob"].get(z, 0)), -ppx[z]))[:2]]
    grid = sorted({drop_z, *clean_z, exc_z, *pos_z})
    return grid, sorted(best2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="study_0292")
    args = ap.parse_args()
    S = load_study(args.study)
    nz = len(S["cat"])
    grid_z, close_z = pick_tiles(S)
    top2 = S["prob"].nlargest(2)
    scan_score = top2.mean()

    plt.rcParams.update({"font.size": 12, "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                         "axes.edgecolor": "#3a3f4b", "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(18, 23), facecolor=BG)
    outer = GridSpec(3, 1, figure=fig, height_ratios=[1.45, 2.1, 1.05], hspace=0.13,
                     left=0.05, right=0.95, top=0.925, bottom=0.02)
    gA = outer[0].subgridspec(2, 1, height_ratios=[1, 0.3], hspace=0.42)
    gB = outer[1].subgridspec(2, 4, hspace=0.16, wspace=0.06)
    gC = outer[2].subgridspec(1, 4, wspace=0.06)
    fig.suptitle(f"From CT volume to slice labels to scan score: {S['sid']} (CT-1, CV fold {S['fold']}, "
                 f"{nz} axial slices, 8 mm)", fontsize=19, fontweight="bold", color="white")
    fig.text(0.5, 0.951, f"E7_ls scan score = Top-2 mean of slice probabilities = {scan_score:.3f}  |  "
             "Best-case illustration (within-scan slice AUC 1.00; mean over 50 masked CV scans 0.87)",
             ha="center", fontsize=12.5, color="#aab2bf")

    # ---------------- Panel A: z-profile
    ax = fig.add_subplot(gA[0])
    ax.set_facecolor(PANEL)
    z = np.arange(nz)
    ax.bar(z, S["lung_px"] / 1000, color=[CAT_COLORS[c] for c in S["cat"]], width=0.85, zorder=2)
    ax.axhline(pdp.MIN_LUNG_PX / 1000, color="#aab2bf", ls=":", lw=1.2, zorder=3)
    for zz in grid_z:
        ax.text(zz, -4.5, "▲", ha="center", va="top", fontsize=10, color="white")
    ax.set_ylim(-9, S["lung_px"].max() / 1000 * 1.12)
    ax.set_xlim(-0.8, nz - 0.2)
    ax.set_xlabel("axial slice index z  (inferior → superior)   ▲ = shown in panel B")
    ax.set_ylabel("lung area (k px)")
    ax.grid(axis="y", color="#2a2f3a", zorder=0)
    ax2 = ax.twinx()
    pz = S["prob"].sort_index()
    ax2.plot(pz.index, pz.values, color="white", lw=2, marker="o", ms=4, zorder=5)
    ax2.scatter(top2.index, top2.values, marker="*", s=420, color="#ffd60a", edgecolor="black", zorder=6)
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_ylabel("E7_ls OOF p(z)")
    ax.set_title("A. Whole-scan profile: every slice is dropped, kept as label 0 / 1, or excluded", loc="left",
                 fontsize=14.5, fontweight="bold", color="white")
    handles = [Patch(color=CAT_COLORS[k], label=f"{CAT_LABELS[k]}  [{(S['cat'] == k).sum()}]") for k in CAT_COLORS]
    handles += [Line2D([], [], color="white", marker="o", ms=4, lw=2, label="E7_ls OOF slice probability p(z)"),
                Line2D([], [], color="#ffd60a", marker="*", ms=16, lw=0, markeredgecolor="black",
                       label=f"Top-2 slices → scan score {scan_score:.3f}"),
                Line2D([], [], color="#aab2bf", ls=":", lw=1.5, label=f"lung-area threshold ({pdp.MIN_LUNG_PX} px)")]
    lax = fig.add_subplot(gA[1])
    lax.axis("off")
    leg = lax.legend(handles=handles, loc="center", fontsize=11, ncol=3, facecolor=PANEL, edgecolor="#3a3f4b",
                     framealpha=1.0, columnspacing=2.0)
    for t in leg.get_texts():
        t.set_color(FG)

    # ---------------- Panel B: 8-slice grid
    for i, zz in enumerate(grid_z[:8]):
        a = fig.add_subplot(gB[i // 4, i % 4])
        c = S["cat"][zz]
        tag = {"dropped": "DROPPED", "excluded": "EXCLUDED", "clean": "LABEL 0", "pathology": "LABEL 1"}[c]
        show(a, S, zz, title=f"z={zz} · lesion {S['path_px'][zz]} px · {p_str(S, zz)}", tag=tag)
        if i == 0:
            a.text(0, 1.13, "B. Slices across the scan (cyan = TotalSegmentator lung, red = radiologist lesion mask; "
                   "frame colour = category)", transform=a.transAxes, fontsize=14.5, fontweight="bold", color="white")

    # ---------------- Panel C: raw vs contour
    for j, zz in enumerate(close_z):
        a_raw = fig.add_subplot(gC[2 * j])
        a_con = fig.add_subplot(gC[2 * j + 1])
        show(a_raw, S, zz, lung_c=False, path_c=False, title=f"z={zz} · raw lung window (2.3x zoom)", zoom=110)
        show(a_con, S, zz, lung_c=False, path_c=True, title=f"lesion {S['path_px'][zz]} px · {p_str(S, zz)}", zoom=110)
        if j == 0:
            a_raw.text(0, 1.12, "C. Ground-glass close-up around the lesion: raw CT (left) vs radiologist contour (right)",
                       transform=a_raw.transAxes, fontsize=14.5, fontweight="bold", color="white")

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "slice_walkthrough.png", dpi=150, facecolor=BG)
    plt.close(fig)

    c = pd.Series(S["cat"]).value_counts()
    print(f"{S['sid']} (CT-1, fold {S['fold']}): {nz} axial slices | scan score (Top-2) {scan_score:.3f} at z={sorted(int(v) for v in top2.index)}")
    for k in CAT_COLORS:
        zs = np.where(S["cat"] == k)[0]
        print(f"  {CAT_LABELS[k]:45s}: {c.get(k, 0):2d}  z={[int(v) for v in zs] if len(zs) <= 8 else f'{zs.min()}..{zs.max()}'}")


if __name__ == "__main__":
    main()
