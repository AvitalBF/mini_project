"""Steps 2-3 of the slice-level DINOv3 MosMedData experiment: patient-level split + lung-ROI slice cache.

Low footprint by design: strictly sequential (one study in memory at a time), CPU only, no GPU.
Run (from dinov3_mosmed/):  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 python scripts/prepare_data.py

Outputs (relative to dinov3_mosmed/):
  splits/train_cv_studies.csv      100 studies (50 masked CT-1 + 50 random CT-0) with 5-fold StratifiedGroupKFold fold ids
  splits/heldout_test_studies.csv  every other MosMedData study (study_id, ct_class, label: 0=CT-0, 1=CT-1..4)
  splits/train_cv_slices.csv       one row per kept lung slice (label, lung/pathology pixel counts, ROI box, npy path)
  cache_slices/*.npy        256x256 uint8 lung-window ROI crops
  figures/sanity_grid.png           4 positive (red pathology contour) + 4 negative slices

Orientation: volumes are LAS (x=L, y=A, z=S). A slice arr[:, :, z] is shown as arr[:, :, z].T[::-1]
(rows = anterior at top, columns = patient left on image right, i.e. radiological view).
"""
import gc
import os
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_FOLDS = 5
N_CT0_TRAIN = 50
LUNG_IDS = [10, 11, 12, 13, 14]  # TotalSegmentator 'total' lung lobes
# Raised from 500 to drop abdomen-heavy lung tips: at 2500 px, 750/758 (98.9%) of positive slices are kept (>= 97% rule).
MIN_LUNG_PX = 2500
MIN_POS_PATH_PX = 50
HU_MIN, HU_MAX = -1350.0, 150.0
MARGIN = 0.15
OUT_SIZE = 256

DATA = Path("/workspace/mosmed_full_data/mosmed_data_unzipped")
TS_DIR = Path("/workspace/totalseg_outputs/MosMedData")
BASE_DIR = Path(__file__).resolve().parent.parent  # dinov3_mosmed/ (scripts live in dinov3_mosmed/scripts/)
SPLITS_DIR = BASE_DIR / "splits"            # train/CV + held-out study lists, slice table
RESULTS_DIR = BASE_DIR / "results"          # summary tables / held-out results
OOF_DIR = RESULTS_DIR / "oof_preds"         # out-of-fold slice predictions per experiment
FIG_DIR = BASE_DIR / "figures"
OUT = BASE_DIR                              # root: gitignored cache_slices/, checkpoints/, *.npz, logs
CACHE = OUT / "cache_slices"


def to_view(a2d):
    """LAS slice (x, y) -> display orientation (rows=anterior-up, cols=x)."""
    return np.ascontiguousarray(a2d.T[::-1])


def roi_box(lung_xy):
    """Square ROI: union x-y lung bbox over the whole study, +15% of its size on each side, then
    side = max(w, h) centred on the lung box. May extend beyond the image (padded in crop_resize)."""
    xs = np.where(lung_xy.any(1))[0]
    ys = np.where(lung_xy.any(0))[0]
    x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
    w = (x1 - x0) * (1 + 2 * MARGIN)
    h = (y1 - y0) * (1 + 2 * MARGIN)
    side = int(round(max(w, h)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx0, by0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return (bx0, bx0 + side, by0, by0 + side)


def crop_resize(view2d, box_view, resample, fill=0.0):
    """Crop (r0,r1,c0,c1), which may lie partly outside the image; outside pixels = fill
    (0 = air at -1350 HU after windowing; 0 = no pathology for masks)."""
    r0, r1, c0, c1 = box_view
    H, W = view2d.shape
    canvas = np.full((r1 - r0, c1 - c0), fill, dtype=np.float32)
    sr0, sr1, sc0, sc1 = max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)
    canvas[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = view2d[sr0:sr1, sc0:sc1]
    im = Image.fromarray(canvas, mode="F")
    return np.asarray(im.resize((OUT_SIZE, OUT_SIZE), resample=resample))


def box_to_view(box, ny):
    """Convert an (x0,x1,y0,y1) box in LAS array coords to (r0,r1,c0,c1) in display coords."""
    x0, x1, y0, y1 = box
    return (ny - y1, ny - y0, x0, x1)


def build_split():
    studies = []
    for p in sorted(DATA.glob("studies/CT-*/*.nii.gz")):
        studies.append({"study_id": p.name.replace(".nii.gz", ""), "ct_class": p.parent.name, "ct_path": str(p)})
    st = pd.DataFrame(studies)
    st["label"] = (st.ct_class != "CT-0").astype(int)
    masked = sorted(p.name.replace("_mask.nii.gz", "") for p in (DATA / "masks").glob("*_mask.nii.gz"))
    assert len(masked) == 50 and set(st.set_index("study_id").loc[masked, "ct_class"]) == {"CT-1"}

    rng = np.random.default_rng(SEED)
    ct0_all = sorted(st.loc[st.ct_class == "CT-0", "study_id"])
    ct0_train = sorted(rng.choice(ct0_all, size=N_CT0_TRAIN, replace=False).tolist())

    tr = st[st.study_id.isin(set(masked) | set(ct0_train))].copy().reset_index(drop=True)
    tr["source_group"] = np.where(tr.study_id.isin(masked), "masked_ct1", "ct0")
    tr["mask_path"] = [str(DATA / "masks" / f"{s}_mask.nii.gz") if g == "masked_ct1" else ""
                       for s, g in zip(tr.study_id, tr.source_group)]
    tr["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    y = (tr.source_group == "masked_ct1").astype(int).values
    for k, (_, va) in enumerate(sgkf.split(tr, y, groups=tr.study_id)):
        tr.loc[va, "fold"] = k
    assert (tr.fold >= 0).all()

    te = st[~st.study_id.isin(tr.study_id)][["study_id", "ct_class", "label"]].reset_index(drop=True)
    overlap = set(tr.study_id) & set(te.study_id)
    assert not overlap and len(tr) + len(te) == len(st), overlap

    tr[["study_id", "ct_class", "label", "source_group", "fold", "ct_path", "mask_path"]].to_csv(
        SPLITS_DIR / "train_cv_studies.csv", index=False)
    te.to_csv(SPLITS_DIR / "heldout_test_studies.csv", index=False)
    return tr, te


def process_study(row):
    sid = row.study_id
    ct_img = nib.load(row.ct_path)
    ts_img = nib.load(TS_DIR / f"{sid}.nii.gz")
    assert ct_img.shape == ts_img.shape and np.allclose(ct_img.affine, ts_img.affine, atol=1e-3), sid
    assert nib.aff2axcodes(ct_img.affine) == ("L", "A", "S"), sid

    lung = np.isin(np.asanyarray(ts_img.dataobj), LUNG_IDS)
    if row.mask_path:
        m_img = nib.load(row.mask_path)
        assert m_img.shape == ct_img.shape and np.allclose(m_img.affine, ct_img.affine, atol=1e-3), sid
        path = np.asanyarray(m_img.dataobj) > 0
    else:
        path = None

    ct = ct_img.get_fdata(dtype=np.float32)
    win = (np.clip(ct, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
    del ct

    nx, ny, nz = ct_img.shape
    box = roi_box(lung.any(2))
    box_v = box_to_view(box, ny)
    lung_px = lung.sum((0, 1))
    lung_z = np.where(lung_px >= MIN_LUNG_PX)[0]
    lz0, lz1 = int(lung_z[0]), int(lung_z[-1])  # study lung z-range (for mid-lung analyses)
    path_px = path.sum((0, 1)) if path is not None else np.zeros(nz, dtype=int)

    rows, n_excl = [], 0
    for z in range(nz):
        if lung_px[z] < MIN_LUNG_PX:
            continue
        p = int(path_px[z])
        if path is None or p == 0:
            label = 0
        elif p >= MIN_POS_PATH_PX:
            label = 1
        else:
            n_excl += 1
            continue
        arr = crop_resize(to_view(win[:, :, z]), box_v, Image.BILINEAR)
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        npy = CACHE / f"{sid}_z{z:03d}.npy"
        np.save(npy, u8)
        rows.append({"study_id": sid, "fold": int(row.fold), "z_idx": z, "label": label,
                     "source_group": row.source_group, "lung_px": int(lung_px[z]), "pathology_px": p,
                     "npy_path": str(npy), "roi_x0": box[0], "roi_x1": box[1], "roi_y0": box[2], "roi_y1": box[3],
                     "lung_z_min": lz0, "lung_z_max": lz1})
    del win, lung, path
    pad = max(0, -box[0], box[1] - nx, -box[2], box[3] - ny)
    return rows, n_excl, (box[1] - box[0]) / (box[3] - box[2]), pad


def sanity_grid(sl, tr):
    rng = np.random.default_rng(SEED)
    pos = sl[sl.label == 1].sample(4, random_state=SEED)
    neg = pd.concat([sl[(sl.label == 0) & (sl.source_group == "ct0")].sample(2, random_state=SEED),
                     sl[(sl.label == 0) & (sl.source_group == "masked_ct1")].sample(2, random_state=SEED)])
    mpaths = tr.set_index("study_id").mask_path
    fig, axes = plt.subplots(2, 4, figsize=(16, 9.4))
    for ax, (_, r) in zip(axes.ravel(), pd.concat([pos, neg]).iterrows()):
        ax.imshow(np.load(r.npy_path), cmap="gray", vmin=0, vmax=255)
        if mpaths[r.study_id]:
            m = np.asanyarray(nib.load(mpaths[r.study_id]).dataobj)[:, :, r.z_idx] > 0
            ny = m.shape[1]
            mv = crop_resize(to_view(m.astype(np.float32)), box_to_view((r.roi_x0, r.roi_x1, r.roi_y0, r.roi_y1), ny),
                             Image.NEAREST)
            if mv.any():
                ax.contour(mv > 0.5, levels=[0.5], colors="red", linewidths=1.2)
        ax.set_title(f"{r.study_id} z={r.z_idx} [{r.source_group}]\nlabel={r.label} path_px={r.pathology_px} "
                     f"lung_px={r.lung_px}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Top: positives (red = pathology mask). Bottom: negatives (2x CT-0, 2x masked CT-1). "
                 "Lung window [-1350,150] HU, ROI crop 256x256", fontsize=11)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(FIG_DIR / "sanity_grid.png", dpi=110)
    plt.close(fig)
    del rng


def resources():
    free_gb = shutil.disk_usage("/workspace").free / 1e9
    avail = [l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]
    load = os.getloadavg()[0]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return f"disk free {free_gb:.0f} GB | RAM avail {int(avail) / 1e6:.0f} GB | load {load:.2f} | GPU (untouched) {gpu}"


def main():
    t0 = time.time()
    for d in (CACHE, SPLITS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    tr, te = build_split()

    for f in CACHE.glob("*.npy"):  # regenerate the cache from scratch (old crops / thresholds)
        f.unlink()
    all_rows, n_excl, aspects, pads = [], 0, [], []
    for i, row in enumerate(tr.itertuples(index=False), 1):
        rows, ex, asp, pad = process_study(row)
        all_rows += rows
        n_excl += ex
        aspects.append(asp)
        pads.append(pad)
        gc.collect()
        if i % 20 == 0:
            print(f"  [{i}/{len(tr)}] {time.time() - t0:.0f}s", flush=True)
    sl = pd.DataFrame(all_rows)
    sl.to_csv(SPLITS_DIR / "train_cv_slices.csv", index=False)
    sanity_grid(sl, tr)

    # leakage checks
    s_folds = sl.groupby("study_id").fold.nunique()
    assert (s_folds == 1).all()
    assert set(sl.study_id) <= set(tr.study_id) and not (set(sl.study_id) & set(te.study_id))
    cache_mb = sum(f.stat().st_size for f in CACHE.glob("*.npy")) / 1e6

    print(f"Resources: {resources()}")
    print(f"Split: {len(tr)} train/CV studies, {len(te)} held-out ({te.ct_class.value_counts().sort_index().to_dict()})")
    for k in range(N_FOLDS):
        ts, ss = tr[tr.fold == k], sl[sl.fold == k]
        print(f"  fold {k}: {len(ts)} studies ({(ts.source_group == 'masked_ct1').sum()} masked / "
              f"{(ts.source_group == 'ct0').sum()} CT-0) | slices {len(ss)}: pos {(ss.label == 1).sum()}, "
              f"neg {(ss.label == 0).sum()} (CT-0 {((ss.label == 0) & (ss.source_group == 'ct0')).sum()})")
    print(f"Total slices {len(sl)}: pos {(sl.label == 1).sum()}, neg {(sl.label == 0).sum()} | "
          f"excluded ambiguous 1-49 px: {n_excl} | lung thr {MIN_LUNG_PX} | ROI W/H {min(aspects):.2f}-{max(aspects):.2f} | "
          f"studies padded {sum(p > 0 for p in pads)} (max {max(pads)} px)")
    print(f"Cache: {len(list(CACHE.glob('*.npy')))} .npy files, {cache_mb:.1f} MB | "
          f"leakage: train/held-out overlap 0, each study in exactly 1 fold | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
