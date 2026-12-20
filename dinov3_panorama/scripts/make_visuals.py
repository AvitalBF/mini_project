"""Slice walkthrough + side view for one held-out TEST manual-mask PDAC study (E7_ls_2d slice probabilities).

Run (from dinov3_panorama/):  python scripts/make_visuals.py [--study 100608_00001]
Outputs: figures/slice_walkthrough.png, figures/slice_side_view.png
Same dark visual language as dinov3_mosmed/figures/ (make_slice_example.py / make_side_view.py).

Inputs: cache_slices/<id>.npy (exactly the 256x256 uint8 pancreas-ROI slices the model sees), cache_meta/<id>.json
(ROI box, spacing), results/slice_preds/E7_ls_2d.csv, results/panorama_summary.json (pooling rule + val threshold),
and the radiologist mask panorama_labels/manual_labels/<id>.nii.gz (cropped/resampled with the identical ROI recipe;
used only for display). The side view is rebuilt from the cached ROI stack, so it covers the ROI z-range only.

Default study chosen among the 71 manual-mask PDAC TEST studies with 25-55 ROI slices: highest E7_ls within-scan
slice AUC with >= 5 positive slices and all top-3 slices on the lesion. 100608_00001 (within-scan AUC 0.98 vs mean
0.75 over the 71) -> a best-case illustration, not a typical one.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from scipy import ndimage

from common import AGGS, CACHE, FIG_DIR, LABELS, LESION_ID, META, PREDS_DIR, RESULTS_DIR, SPLITS_DIR, aggregate
from prepare_panorama import MIN_POS_PX, crop2d, resize, to_ras, view

MODEL = "E7_ls_2d"
BG, PANEL, FG, SUB = "#0f1115", "#171a21", "#e6e6e6", "#aab2bf"
CAT_COLORS = {"clean": "#3fa7d6", "excluded": "#f4b942", "pdac": "#e5484d"}
CAT_LABELS = {"clean": "Label 0 (0 lesion px)", "excluded": f"Excluded borderline (1-{MIN_POS_PX - 1} lesion px)",
              "pdac": f"Label 1: PDAC lesion (>= {MIN_POS_PX} px, manual mask)"}
CROP_MM = 110  # side-view horizontal window around the lesion
TAGS = {"clean": "LABEL 0", "excluded": "EXCL.", "pdac": "PDAC"}


def load(sid):
    st = pd.read_csv(SPLITS_DIR / "panorama_studies.csv", dtype={"study_id": str}).set_index("study_id")
    r = st.loc[sid]
    assert r.split == "test" and r.mask_type == "manual" and r.scan_label == 1, "pick a manual-mask PDAC test study"
    m = json.loads((META / f"{sid}.json").read_text())
    stack = np.load(CACHE / f"{sid}.npy")
    gt_img = nib.load(LABELS / "manual_labels" / f"{sid}.nii.gz")
    gt, _ = to_ras(np.asanyarray(gt_img.dataobj) == LESION_ID, gt_img.affine)
    x0, x1, y0, y1 = m["box"]
    les = np.stack([resize(view(crop2d(gt[:, :, z], x0, x1, y0, y1, 0)), Image.NEAREST) > 0.5
                    for z in range(m["z0"], m["z1"] + 1)])
    assert list(les.sum((1, 2))) == m["lesion_px"], "lesion re-crop does not match the cached lesion_px"
    p = pd.read_csv(PREDS_DIR / f"{MODEL}.csv", dtype={"study_id": str})
    p = p[p.study_id == sid].set_index("k").sort_index()
    assert len(p) == len(stack)
    lp = np.array(m["lesion_px"])
    cat = np.where(lp >= MIN_POS_PX, "pdac", np.where(lp == 0, "clean", "excluded"))
    summ = json.loads((RESULTS_DIR / "panorama_summary.json").read_text())["models"][MODEL]
    rule = summ["chosen_rule"]
    prob = p.prob.values
    k_lab = np.where(cat != "excluded")[0]
    from common import auc
    return dict(sid=sid, scanner=r.scanner if isinstance(r.scanner, str) else "unknown", stack=stack, les=les, lp=lp,
                cat=cat, prob=prob, z_idx=p.z_idx.values, dz=m["spacing"][2], px_mm=m["side_mm"] / stack.shape[1],
                rule=rule, thr=summ["thresholds_from_val"]["youden"], score=aggregate(prob, rule),
                scores={a: aggregate(prob, a) for a in AGGS},
                within_auc=auc(cat[k_lab] == "pdac", prob[k_lab]),
                mean_auc=summ["localization_manual_pdac_test"]["within_scan_slice_auc"]["mean"])


def style():
    plt.rcParams.update({"font.size": 12, "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                         "axes.edgecolor": "#3a3f4b", "font.family": "DejaVu Sans"})


def walkthrough(S):
    n = len(S["prob"])
    ncol = 8
    nrow = int(np.ceil(n / ncol))
    top3 = set(np.argsort(-S["prob"])[:3].tolist())
    style()
    fig = plt.figure(figsize=(20, 6.2 + 2.75 * nrow), facecolor=BG)
    outer = GridSpec(2, 1, figure=fig, height_ratios=[3.6, 2.75 * nrow], hspace=0.1,
                     left=0.04, right=0.96, top=1 - 1.25 / (6.2 + 2.75 * nrow), bottom=0.015)
    gA = outer[0].subgridspec(2, 1, height_ratios=[1, 0.32], hspace=0.5)
    gB = outer[1].subgridspec(nrow, ncol, hspace=0.2, wspace=0.05)
    fig.suptitle(f"Every pancreas-ROI slice of held-out TEST study {S['sid']} (PDAC, manual mask, {S['scanner']}, "
                 f"{n} slices, {S['dz']:g} mm)", fontsize=19, fontweight="bold", color="white",
                 y=1 - 0.3 / (6.2 + 2.75 * nrow))
    fig.text(0.5, 1 - 0.78 / (6.2 + 2.75 * nrow),
             f"{MODEL} scan score = {S['rule']} of slice probabilities = {S['score']:.3f}  (val Youden threshold "
             f"{S['thr']:.3f} → {'PDAC' if S['score'] >= S['thr'] else 'non-PDAC'})  |  Best-case illustration: within-scan "
             f"slice AUC {S['within_auc']:.2f} vs mean {S['mean_auc']:.2f} over 71 manual-mask test PDAC scans",
             ha="center", fontsize=12.5, color=SUB)

    # ---- A: z-profile
    ax = fig.add_subplot(gA[0])
    ax.set_facecolor(PANEL)
    k = np.arange(n)
    ax.bar(k, S["lp"] / 1000, color=[CAT_COLORS[c] for c in S["cat"]], width=0.85, zorder=2)
    ax.set_xlim(-0.8, n - 0.2)
    ax.set_ylim(0, max(S["lp"].max() / 1000 * 1.15, 0.1))
    ax.set_xticks(k[::2])
    ax.set_xticklabels([str(z) for z in S["z_idx"][::2]], fontsize=10)
    ax.set_xlabel("axial slice index z_idx  (inferior → superior; ROI = TotalSegmentator pancreas z-range ± 2)")
    ax.set_ylabel("lesion area (k px, 256² ROI)")
    ax.grid(axis="y", color="#2a2f3a", zorder=0)
    ax2 = ax.twinx()
    ax2.plot(k, S["prob"], color="white", lw=2, marker="o", ms=4, zorder=5)
    ax2.scatter(sorted(top3), S["prob"][sorted(top3)], marker="*", s=420, color="#ffd60a", edgecolor="black", zorder=6)
    ax2.axhline(S["thr"], color="#ffd60a", ls="--", lw=1.3, zorder=4)
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_ylabel(f"{MODEL} p(z)")
    ax.set_title("A. Whole-ROI profile: manual lesion area per slice (bars) and E7_ls slice probability (line)",
                 loc="left", fontsize=14.5, fontweight="bold", color="white")
    handles = [Patch(color=CAT_COLORS[c], label=f"{CAT_LABELS[c]}  [{(S['cat'] == c).sum()}]") for c in CAT_COLORS]
    handles += [Line2D([], [], color="white", marker="o", ms=4, lw=2, label=f"{MODEL} slice probability p(z)"),
                Line2D([], [], color="#ffd60a", marker="*", ms=16, lw=0, markeredgecolor="black", label="Top-3 slices"),
                Line2D([], [], color="#ffd60a", ls="--", lw=1.5,
                       label=f"val Youden threshold {S['thr']:.3f} ({S['rule']} scan score {S['score']:.3f})")]
    lax = fig.add_subplot(gA[1])
    lax.axis("off")
    leg = lax.legend(handles=handles, loc="center", fontsize=11, ncol=3, facecolor=PANEL, edgecolor="#3a3f4b",
                     framealpha=1.0, columnspacing=2.0)
    for t in leg.get_texts():
        t.set_color(FG)

    # ---- B: all slices
    for i in range(nrow * ncol):
        a = fig.add_subplot(gB[i // ncol, i % ncol])
        a.set_xticks([])
        a.set_yticks([])
        if i >= n:
            a.axis("off")
            continue
        c = S["cat"][i]
        a.imshow(S["stack"][i], cmap="gray", vmin=0, vmax=255)
        if S["les"][i].any():
            a.contour(S["les"][i], levels=[0.5], colors="#ff3b3b", linewidths=1.3)
        for s in a.spines.values():
            s.set_color(CAT_COLORS[c])
            s.set_linewidth(4 if c == "pdac" else 2.5)
        star = " ★" if i in top3 else ""
        a.set_title(f"z={S['z_idx'][i]} · p={S['prob'][i]:.2f}{star}", color="#ffd60a" if star else FG,
                    fontsize=11.5, pad=4, fontweight="bold" if star else "normal")
        a.text(0.03, 0.96, TAGS[c], transform=a.transAxes, color="white", fontsize=10, fontweight="bold", va="top",
               bbox=dict(facecolor=CAT_COLORS[c], edgecolor="none", pad=2.5, alpha=0.95))
        if S["lp"][i]:
            a.text(0.97, 0.04, f"{S['lp'][i]} px", transform=a.transAxes, color="white", fontsize=9.5, ha="right",
                   bbox=dict(facecolor=BG, edgecolor="none", pad=1.5, alpha=0.7))
        if i == 0:
            a.text(0, 1.2, "B. All slices in z order, exactly as the model sees them (window [-125, 225] HU, 256×256; "
                   "red = radiologist PDAC contour; frame colour = slice label; ★ = top-3 p)",
                   transform=a.transAxes, fontsize=14.5, fontweight="bold", color="white")
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "slice_walkthrough.png", dpi=150, facecolor=BG)
    plt.close(fig)


def side_view(S):
    st, les, prob, cat = S["stack"], S["les"], S["prob"], S["cat"]
    n, H, W = st.shape  # rows: anterior -> posterior, cols: patient right -> left (radiological view)
    lab, nb = ndimage.label(les, structure=np.ones((3, 3, 3)))
    sizes = ndimage.sum(les, lab, range(1, nb + 1))
    big = lab == 1 + int(np.argmax(sizes))
    ck, cr, cc = (int(round(v)) for v in ndimage.center_of_mass(big))
    ks = np.where(big.any((1, 2)))[0]
    dz = S["dz"]
    cw = min(W, int(round(CROP_MM / S["px_mm"])))  # horizontal window centred on the lesion (true proportions kept)

    def win(c):
        c0 = int(np.clip(c - cw // 2, 0, W - cw))
        return slice(c0, c0 + cw)
    sr, sc = win(cr), win(cc)
    wmm = cw * S["px_mm"]
    views = [("Sagittal (side view)", lambda a: a[:, sr, cc], "through lesion centroid", ("A", "P")),
             ("Coronal (front view)", lambda a: a[:, cr, sc], "through lesion centroid", ("R", "L"))]
    H_IN = 8.0
    s = H_IN / (n * dz)
    w_img = wmm * s
    if w_img > 7.0:  # very thin ROI: cap width, aspect still exact
        s = 7.0 / wmm
        H_IN, w_img = n * dz * s, 7.0
    w_strip = 4.8
    L, GAP, R, B, T = 1.1, 0.35, 0.9, 1.35, 1.75
    Wf = L + 2 * w_img + GAP + GAP + 0.3 + w_strip + R
    Hf = B + H_IN + T
    style()
    fig = plt.figure(figsize=(Wf, Hf), facecolor=BG)
    ylim = (-0.5, n - 0.5)
    left = L
    axes = []
    for title, fn, sub, (lo, hi) in views:
        ax = fig.add_axes([left / Wf, B / Hf, w_img / Wf, H_IN / Hf])
        left += w_img + GAP
        ext = (0, wmm, -0.5, n - 0.5)
        ax.imshow(fn(st), cmap="gray", vmin=0, vmax=255, origin="lower", extent=ext, interpolation="bilinear")
        pm = fn(les).astype(float)
        red = np.zeros(pm.shape + (4,))
        red[..., 0], red[..., 1], red[..., 2], red[..., 3] = 1.0, 0.23, 0.23, 0.45 * pm
        ax.imshow(red, origin="lower", extent=ext, interpolation="nearest")
        if pm.any():
            ax.contour(pm, levels=[0.5], colors="#ff3b3b", linewidths=1.3, origin="lower", extent=ext)
        for zb in np.arange(n + 1) - 0.5:
            ax.axhline(zb, color="white", lw=0.4, ls=(0, (3, 3)), alpha=0.3)
        band = 0.035 * wmm
        for z in range(n):
            ax.add_patch(Rectangle((0, z - 0.5), band, 1, color=CAT_COLORS[cat[z]], lw=0, zorder=5))
        ax.set_xlim(0, wmm)
        ax.set_ylim(*ylim)
        ax.set_aspect(dz)
        ax.set_xticks([])
        ax.text(0.07, 0.985, lo, transform=ax.transAxes, color=SUB, fontsize=13, fontweight="bold", va="top")
        ax.text(0.97, 0.985, hi, transform=ax.transAxes, color=SUB, fontsize=13, fontweight="bold", va="top", ha="right")
        ax.set_title(f"{title}\n{sub}", color="white", fontsize=13.5, fontweight="bold", pad=8)
        sx = wmm - 62
        ax.add_patch(Rectangle((sx - 6, -0.45), 62, 1.9, color=BG, alpha=0.75, lw=0, zorder=6))  # bottom 2 slices
        ax.plot([sx, sx + 50], [-0.1, -0.1], color="white", lw=3, zorder=7)
        ax.text(sx + 25, 0.15, "50 mm", ha="center", va="bottom", fontsize=10.5, color="white", zorder=7)
        axes.append(ax)
    tick_k = np.arange(0, n, 2)
    axes[0].set_yticks(tick_k)
    axes[0].set_yticklabels([str(S["z_idx"][k]) for k in tick_k], fontsize=9.5)
    axes[0].set_ylabel(f"axial slice z_idx  ({dz:g} mm;  superior ↑)", fontsize=12.5)
    axes[1].tick_params(labelleft=False)

    ax = fig.add_axes([(left + 0.3) / Wf, B / Hf, w_strip / Wf, H_IN / Hf])
    ax.set_facecolor(PANEL)
    pos = np.where(cat == "pdac")[0]
    if len(pos):
        ax.axhspan(pos.min() - 0.5, pos.max() + 0.5, color="#e5484d", alpha=0.13, lw=0, zorder=0)
    for z in range(n):
        ax.add_patch(Rectangle((-0.30, z - 0.45), 0.22, 0.9, color=CAT_COLORS[cat[z]], lw=0))
    kk = np.arange(n)
    ax.barh(kk, prob, height=0.7, color="#5b6b8c", alpha=0.55, zorder=2)
    ax.plot(prob, kk, color="white", lw=2, marker="o", ms=4, zorder=3)
    top3 = np.argsort(-prob)[:3]
    ax.scatter(prob[top3], top3, marker="*", s=360, color="#ffd60a", edgecolor="black", zorder=4)
    ax.axvline(S["thr"], color="#ffd60a", ls="--", lw=1.4, zorder=3)
    ax.text(S["thr"] - 0.015, 0.2, f"val Youden thr {S['thr']:.2f}", color="#ffd60a", fontsize=9.5, ha="right",
            va="center", bbox=dict(facecolor=PANEL, edgecolor="none", pad=1.5))
    for zb in np.arange(n + 1) - 0.5:
        ax.axhline(zb, color="white", lw=0.4, ls=(0, (3, 3)), alpha=0.18)
    ax.axvline(0, color="#3a3f4b", lw=1)
    ax.set_xlim(-0.34, 1.08)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(f"{MODEL} slice probability p(z)")
    ax.set_yticks(tick_k)
    ax.set_yticklabels([str(S["z_idx"][k]) for k in tick_k], fontsize=9.5)
    ax.tick_params(labelleft=False, labelright=True, right=True)
    ax.set_title(f"Slice labels + {MODEL} p(z)\n{S['rule']} scan score = {S['score']:.3f}", color="white",
                 fontsize=13.5, fontweight="bold", pad=8)

    counts = pd.Series(cat).value_counts()
    handles = [Patch(color=CAT_COLORS[c], label=f"{CAT_LABELS[c]}  [{counts.get(c, 0)}]") for c in CAT_COLORS]
    handles += [Patch(facecolor=(1, 0.23, 0.23, 0.45), edgecolor="#ff3b3b", label="Radiologist PDAC mask"),
                Patch(facecolor=(0.9, 0.28, 0.3, 0.25), label="Ground-truth lesion span (label-1 slices)"),
                Line2D([], [], color="#ffd60a", marker="*", ms=15, lw=0, markeredgecolor="black", label="Top-3 slices"),
                Line2D([], [], color="#ffd60a", ls="--", lw=1.5, label="val Youden threshold (scan level)")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=10.5, facecolor=PANEL, edgecolor="#3a3f4b",
                     bbox_to_anchor=(0.5, 0.005), columnspacing=1.4)
    for t in leg.get_texts():
        t.set_color(FG)
    fig.text(0.5, 1 - 0.3 / Hf, f"Pancreas ROI along z: TEST study {S['sid']} (PDAC, {S['scanner']}), side and front views",
             ha="center", va="top", fontsize=17, fontweight="bold", color="white")
    fig.text(0.5, 1 - 0.75 / Hf, f"Rebuilt from the cached ROI stack ({CROP_MM} mm window around the lesion) · true proportions ({S['px_mm']:.2f} mm px, "
             f"{dz:g} mm slices) · each dashed band = one axial slice · largest lesion spans z_idx="
             f"{S['z_idx'][ks.min()]}-{S['z_idx'][ks.max()]} ({int(sizes.max())} ROI voxels)",
             ha="center", va="top", fontsize=11.5, color=SUB)
    fig.savefig(FIG_DIR / "slice_side_view.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="100608_00001")
    args = ap.parse_args()
    S = load(args.study)
    walkthrough(S)
    ks = side_view(S)
    top3 = np.argsort(-S["prob"])[:3]
    print(f"{S['sid']}: {len(S['prob'])} slices | {S['rule']} score {S['score']:.3f} (thr {S['thr']:.3f}) | "
          f"within-scan AUC {S['within_auc']:.3f} | top-3 z_idx {[int(S['z_idx'][k]) for k in top3]} "
          f"lesion px {[int(S['lp'][k]) for k in top3]} | largest lesion z_idx {S['z_idx'][ks.min()]}-{S['z_idx'][ks.max()]}")
    print("scan scores:", {a: round(v, 3) for a, v in S["scores"].items()})


if __name__ == "__main__":
    main()
