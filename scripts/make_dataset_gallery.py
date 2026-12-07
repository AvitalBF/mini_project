#!/usr/bin/env python
"""Visual gallery of the 5 project datasets -> one multi-page PDF + one PNG per page.

    python src/make_dataset_gallery.py            # ~2-4 min, CPU only

Read-only on /mnt/nas/CT_project_datasets: zips are opened in read mode, one scan at a time is copied to
a temp dir (deleted right after), label files are only read. Outputs go to outputs/dataset_gallery/.

Per dataset: 2 pages (A = negatives, B = positives; MosMedData: A = CT-0/CT-1, B = CT-2/CT-3), each with a
header summary box and 2 scan rows. Every volume is reoriented to LPS, so all views are in radiological
convention (patient right on image left, anterior on top in axial, superior on top in coronal/sagittal),
and drawn in millimetres so anisotropic voxels keep their true proportions.
"""

from __future__ import annotations

import csv
import random
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectre_benchmark.datasets import (  # noqa: E402
    NAS, PICAI, Panorama, RSNACSF, RSNAPE, _dicom_dir_to_nifti, _read_xlsx)

OUT = Path("/workspace/outputs/dataset_gallery")
PAGES = OUT / "pages"
MOSMED = Path("/workspace/mosmed_full_data/mosmed_data_unzipped/studies")
SEED = 7
DPI = 200

WIN = {  # (low, high) display window in HU; None = per-scan MRI percentiles
    "MosMedData": (-1350, 150), "PANORAMA": (-150, 250), "RSNA_CSF": (-500, 1300),
    "RSNA_PED": (-250, 450), "PI-CAI": None,
}
WIN_TEXT = {
    "MosMedData": "Lung window [-1350, 150] HU (W 1500 / L -600)",
    "PANORAMA": "Abdomen soft-tissue window [-150, 250] HU (W 400 / L 50)",
    "RSNA_CSF": "Bone window [-500, 1300] HU (W 1800 / L 400)",
    "RSNA_PED": "PE / vascular window [-250, 450] HU (W 700 / L 100)",
    "PI-CAI": "MRI: per-scan 1st-99th percentile contrast stretch (no HU)",
}


# ----------------------------------------------------------------------------------------------- loading
def load(path: Path) -> sitk.Image:
    return sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")


def to_grid(mask: sitk.Image, ref: sitk.Image) -> np.ndarray:
    """Nearest-neighbour resample of a label map onto ref's grid -> (z, y, x) int array."""
    m = sitk.Resample(mask, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, mask.GetPixelID())
    return sitk.GetArrayFromImage(m).astype(np.int16)


def read_dicom_study(ad, uid: str, tmp: Path, want_slice: int | None = None):
    """Copy one study's DICOM files out of the zip (read-only), build the volume, and optionally return
    the physical origin of instance `<want_slice>.dcm` (RSNA_CSF bounding boxes refer to it)."""
    import zipfile
    if ad._zip is None:
        ad._zip = zipfile.ZipFile(ad.zip_path)
    dcm = tmp / "dcm"
    dcm.mkdir()
    single = None
    for i, m in enumerate(ad._index[uid]):
        dst = dcm / f"{i:05d}.dcm"
        with ad._zip.open(m) as s, open(dst, "wb") as d:
            shutil.copyfileobj(s, d, 1 << 20)
        if want_slice is not None and m.rsplit("/", 1)[-1] == f"{want_slice}.dcm":
            single = sitk.ReadImage(str(dst))
    vol = load(_dicom_dir_to_nifti(dcm, tmp / "scan.nii"))
    shutil.rmtree(dcm)
    return vol, single


# ----------------------------------------------------------------------------------------------- panels
@dataclass
class Panel:
    img: np.ndarray            # 2-D, rows top->bottom as displayed
    sr: float                  # row spacing (mm)
    sc: float                  # column spacing (mm)
    title: str
    mask: np.ndarray | None = None
    box: tuple | None = None   # (r0, c0, r1, c1) in pixel coords
    hline: float | None = None  # row index of a reference line
    crop: bool = True


@dataclass
class Scan:
    sid: str
    label: str
    shape: tuple               # original (X, Y, Z)
    spacing: tuple             # (sx, sy, sz) mm
    panels: list[Panel] = field(default_factory=list)
    note: str = ""


def views(arr, sp, k, j, i):
    """Axial slice k, coronal row j, sagittal column i of an LPS (z, y, x) array."""
    sx, sy, sz = sp
    ax = arr[k]
    co = np.flipud(arr[:, j, :])
    sa = np.flipud(arr[:, :, i])
    return (ax, sy, sx), (co, sz, sx), (sa, sz, sy)


def com(mask3d):
    z, y, x = np.nonzero(mask3d)
    return int(np.median(z)), int(np.median(y)), int(np.median(x))


def body_crop(img, thr, margin=6):
    m = img > thr
    if m.sum() < 50:
        return 0, img.shape[0], 0, img.shape[1]
    r, c = np.nonzero(m)
    return (max(r.min() - margin, 0), min(r.max() + margin + 1, img.shape[0]),
            max(c.min() - margin, 0), min(c.max() + margin + 1, img.shape[1]))


def draw(ax, p: Panel, win, crop_thr):
    img = p.img.astype(np.float32)
    r0, r1, c0, c1 = body_crop(img, crop_thr) if p.crop and crop_thr is not None else (0, img.shape[0], 0, img.shape[1])
    img = img[r0:r1, c0:c1]
    h, w = img.shape
    ext = [0, w * p.sc, h * p.sr, 0]
    ax.imshow(img, cmap="gray", vmin=win[0], vmax=win[1], extent=ext, interpolation="bilinear")
    if p.mask is not None and p.mask.any():
        m = p.mask[r0:r1, c0:c1]
        xs, ys = (np.arange(w) + 0.5) * p.sc, (np.arange(h) + 0.5) * p.sr
        ax.contour(xs, ys, m.astype(float), levels=[0.5], colors=["#ff3030"], linewidths=1.0, alpha=0.85)
    if p.box is not None:
        br0, bc0, br1, bc1 = p.box
        ax.add_patch(Rectangle(((bc0 - c0) * p.sc, (br0 - r0) * p.sr), (bc1 - bc0) * p.sc, (br1 - br0) * p.sr,
                               fill=False, ec="#ff3030", lw=1.2))
    if p.hline is not None:
        ax.axhline((p.hline - r0 + 0.5) * p.sr, color="#ffd400", lw=0.8, ls="--", alpha=0.8)
    ax.set_title(p.title, fontsize=9, color="#222")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def render_page(pdf, fname, ds, header, scans: list[Scan], win_fn, crop_thr, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.015, 0.965, f"{ds}", fontsize=20, weight="bold", va="top")
    fig.text(0.015, 0.915, subtitle, fontsize=11, color="#444", va="top")
    fig.text(0.40, 0.975, header, fontsize=8.6, va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", fc="#f2f5f9", ec="#9aa7b8"))
    top, bottom = 0.80, 0.02
    row_h = (top - bottom) / len(scans)
    for r, s in enumerate(scans):
        y1 = top - r * row_h
        color = "#1a7f37" if s.label.startswith(("NEG", "CT-0")) else "#c0392b"
        fig.text(0.015, y1 - 0.005,
                 f"{s.label}   |   ID: {s.sid}   |   shape (X, Y, Z) = {s.shape}   |   "
                 f"spacing = ({s.spacing[0]:.2f}, {s.spacing[1]:.2f}, {s.spacing[2]:.2f}) mm"
                 + (f"   |   {s.note}" if s.note else ""),
                 fontsize=10, weight="bold", color=color, va="top")
        n = len(s.panels)
        pw = 0.97 / max(n, 4)
        x0 = 0.015 + (0.97 - pw * n) / 2
        for c, p in enumerate(s.panels):
            ax = fig.add_axes([x0 + c * pw + 0.004, y1 - row_h + 0.01, pw - 0.008, row_h - 0.06])
            draw(ax, p, win_fn(s), crop_thr)
    fig.savefig(PAGES / fname, dpi=DPI)
    pdf.savefig(fig)
    plt.close(fig)
    print(f"  page -> {PAGES / fname}", flush=True)


def meta(img: sitk.Image):
    return tuple(int(v) for v in img.GetSize()), tuple(float(v) for v in img.GetSpacing())


def typical(scans: list[Scan]) -> str:
    shp = np.median(np.array([s.shape for s in scans]), 0).astype(int)
    spc = np.median(np.array([s.spacing for s in scans]), 0)
    zs = [s.shape[2] for s in scans]
    return (f"Typical shape (X,Y,Z): ~{tuple(int(v) for v in shp)} (Z {min(zs)}-{max(zs)} in examples)\n"
            f"Typical spacing      : ~({spc[0]:.2f}, {spc[1]:.2f}, {spc[2]:.2f}) mm  [median of {len(scans)} shown scans]")


def hu_win(name):
    return lambda s: WIN[name]


# ----------------------------------------------------------------------------------------------- datasets
def lung_mask(arr):
    """Aerated lung = air-like voxels (-950..-500 HU) NOT connected to the axial-slice border
    (removes outside air, out-of-FOV padding and the table)."""
    from scipy import ndimage
    air = (arr > -1100) & (arr < -500)
    lab, _ = ndimage.label(air, structure=np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                                                     [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                                                     [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]))
    border = np.unique(np.concatenate([lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    inside = air & ~np.isin(lab, border)
    return inside & (arr > -950)


def chest_views(arr, sp, label_k=None):
    """Axial at the slice with the most aerated lung, coronal through the lung centre,
    sagittal through the right lung."""
    lung = lung_mask(arr)
    k = int(np.argmax(lung.sum((1, 2)))) if label_k is None else label_k
    _, j, _ = com(lung)
    xs = np.nonzero(lung.any((0, 1)))[0]
    i = int(np.percentile(xs, 25)) if len(xs) else arr.shape[2] // 2  # patient right = low x in LPS
    a, c, s = views(arr, sp, k, j, i)
    return k, j, i, a, c, s


def mosmed():
    print("[MosMedData]", flush=True)
    counts = {c: len(list((MOSMED / c).glob("*.nii.gz"))) for c in ["CT-0", "CT-1", "CT-2", "CT-3", "CT-4"]}
    rng = random.Random(SEED)
    desc = {"CT-0": "no COVID-19 findings", "CT-1": "<25% lung involvement", "CT-2": "25-50% involvement",
            "CT-3": "50-75% involvement"}
    scans = []
    for c in ["CT-0", "CT-1", "CT-2", "CT-3"]:
        f = rng.choice(sorted((MOSMED / c).glob("*.nii.gz")))
        img = load(f)
        arr = sitk.GetArrayFromImage(img)
        sp = img.GetSpacing()
        k, j, i, a, co, sa = chest_views(arr, sp)
        shape, spacing = meta(img)
        scans.append(Scan(f.name.replace(".nii.gz", ""), f"{c}  ({desc[c]})", shape, spacing, [
            Panel(*a, f"Axial (z={k})"), Panel(*co, f"Coronal (y={j})"), Panel(*sa, f"Sagittal, right lung (x={i})")]))
        print(f"  {c}: {f.name} {shape}", flush=True)
    n = sum(counts.values())
    bal = ", ".join(f"{k} {v}" for k, v in counts.items())
    header = lambda: ("Modality / region : CT, chest (lungs) -- COVID-19 severity (Moscow, 2020)\n"
                      f"Total scans n     : {n}  (benchmark binary: CT-0 vs CT-1..4)\n"
                      f"Class balance     : {bal}\n"
                      f"                    binary: {counts['CT-0']} negative / {n - counts['CT-0']} positive\n"
                      f"{typical(scans)}\n"
                      f"Display window    : {WIN_TEXT['MosMedData']}")
    return [("MosMedData", header, scans[:2], "Severity CT-0 (normal) and CT-1 (mild)"),
            ("MosMedData", header, scans[2:], "Severity CT-2 (moderate) and CT-3 (severe)")], hu_win("MosMedData"), -500


def panorama():
    print("[PANORAMA]", flush=True)
    ad = Panorama()
    rows = _read_xlsx(NAS / "PANORAMA/panorama_labels/clinical_information.xlsx")
    lab = {r["PANORAMA_study_id"]: r["label"] for r in rows}
    man = NAS / "PANORAMA/panorama_labels/manual_labels"
    auto = NAS / "PANORAMA/panorama_labels/automatic_labels"
    rng = random.Random(SEED)
    neg_pool = sorted(s for s, l in lab.items() if l == "non-PDAC" and s in ad._where and (auto / f"{s}.nii.gz").exists())
    pos_pool = sorted(s for s, l in lab.items() if l == "PDAC" and s in ad._where and (man / f"{s}.nii.gz").exists())
    scans = []
    for sid, pos in [(x, False) for x in rng.sample(neg_pool, 2)] + [(x, True) for x in rng.sample(pos_pool, 2)]:
        with tempfile.TemporaryDirectory(prefix="gallery_") as t:
            from spectre_benchmark.datasets import Case
            img = load(ad.materialize(Case(sid, int(pos), "", sid), Path(t)))
        arr = sitk.GetArrayFromImage(img)
        sp = img.GetSpacing()
        shape, spacing = meta(img)
        if pos:
            les = to_grid(sitk.ReadImage(str(man / f"{sid}.nii.gz")), img) == 1
            k = int(np.argmax(les.sum((1, 2))))
            _, j, i = com(les)
            a, co, sa = views(arr, sp, k, j, i)
            area = les[k].sum() * sp[0] * sp[1]
            ml = les.sum() * np.prod(sp) / 1000
            scans.append(Scan(sid, "POSITIVE: PDAC", shape, spacing, [
                Panel(*a, f"Axial z={k} (largest lesion section)"),
                Panel(*a, f"Same + manual lesion contour ({area:.0f} mm²)", mask=les[k]),
                Panel(*co, f"Coronal (y={j})", mask=np.flipud(les[:, j, :])),
                Panel(*sa, f"Sagittal (x={i})", mask=np.flipud(les[:, :, i]))],
                note=f"tumour volume ≈ {ml:.1f} mL (manual_labels)"))
        else:
            panc = np.isin(to_grid(sitk.ReadImage(str(auto / f"{sid}.nii.gz")), img), [1, 4, 5])
            k = int(np.argmax(panc.sum((1, 2))))
            _, j, i = com(panc)
            a, co, sa = views(arr, sp, k, j, i)
            scans.append(Scan(sid, "NEGATIVE: non-PDAC", shape, spacing, [
                Panel(*a, f"Axial z={k} (through pancreas)"), Panel(*co, f"Coronal (y={j})"),
                Panel(*sa, f"Sagittal (x={i})")], note="slices centred on the auto-segmented pancreas"))
        print(f"  {sid} pos={pos} {shape}", flush=True)
    ad.close()
    c = Counter(lab.values())
    header = lambda: ("Modality / region : CT (contrast, portal-venous), abdomen -- pancreas\n"
                      f"Total scans n     : {len(lab)} studies in clinical_information.xlsx\n"
                      f"Class balance     : non-PDAC {c['non-PDAC']} / PDAC {c['PDAC']} "
                      f"({100 * c['PDAC'] / len(lab):.1f}% positive)\n"
                      f"{typical(scans)}\n"
                      f"Display window    : {WIN_TEXT['PANORAMA']}\n"
                      "Overlay           : red = manual PDAC lesion mask (label 1)")
    return [("PANORAMA", header, scans[:2], "Pancreatic ductal adenocarcinoma (PDAC) -- negatives"),
            ("PANORAMA", header, scans[2:], "PDAC positives: clean slice vs. lesion contour")], hu_win("PANORAMA"), -500


def rsna_csf():
    print("[RSNA_CSF]", flush=True)
    ad = RSNACSF()
    root = NAS / "RSNA_CSF"
    with open(root / "train.csv") as f:
        rows = {r["StudyInstanceUID"]: r for r in csv.DictReader(f)}
    boxes: dict[str, list] = {}
    with open(root / "train_bounding_boxes.csv") as f:
        for r in csv.DictReader(f):
            boxes.setdefault(r["StudyInstanceUID"], []).append(r)
    rng = random.Random(SEED)
    neg = rng.sample(sorted(u for u, r in rows.items() if r["patient_overall"] == "0" and u in ad._index), 2)
    pos = rng.sample(sorted(u for u, r in rows.items() if r["patient_overall"] == "1" and u in boxes and u in ad._index), 2)
    scans = []
    for uid in neg + pos:
        is_pos = uid in pos
        b = max(boxes[uid], key=lambda r: float(r["width"]) * float(r["height"])) if is_pos else None
        with tempfile.TemporaryDirectory(prefix="gallery_") as t:
            img, single = read_dicom_study(ad, uid, Path(t), int(float(b["slice_number"])) if b else None)
        arr = sitk.GetArrayFromImage(img)
        sp = img.GetSpacing()
        shape, spacing = meta(img)
        bone = arr > 250
        _, j, i = com(bone)
        verts = [f"C{v}" for v in range(1, 8) if rows[uid][f"C{v}"] == "1"]
        if is_pos and single is not None:
            x, y, w, h = (float(b[k]) for k in ("x", "y", "width", "height"))
            p0 = img.TransformPhysicalPointToContinuousIndex(single.TransformContinuousIndexToPhysicalPoint((x, y, 0)))
            p1 = img.TransformPhysicalPointToContinuousIndex(single.TransformContinuousIndexToPhysicalPoint((x + w, y + h, 0)))
            k = int(round(p0[2]))
            box = (min(p0[1], p1[1]), min(p0[0], p1[0]), max(p0[1], p1[1]), max(p0[0], p1[0]))
            a, co, sa = views(arr, sp, k, j, i)
            kk = arr.shape[0] - 1 - k  # row of slice k in the flipped sagittal/coronal views
            panels = [Panel(*a, f"Axial z={k} (fracture slice)"),
                      Panel(*a, "Same + RSNA fracture bounding box", box=box),
                      Panel(*sa, f"Sagittal midline (x={i}); dashed = axial level", hline=kk),
                      Panel(*co, f"Coronal (y={j})", hline=kk)]
            note = f"fractured: {', '.join(verts)}"
        else:
            zs = np.nonzero(bone.any((1, 2)))[0]
            k = int(np.median(zs))
            a, co, sa = views(arr, sp, k, j, i)
            panels = [Panel(*a, f"Axial z={k} (mid spine)"), Panel(*sa, f"Sagittal midline (x={i})"),
                      Panel(*co, f"Coronal (y={j})")]
            note = "no fracture C1-C7"
        scans.append(Scan(uid, "POSITIVE: fracture" if is_pos else "NEGATIVE: no fracture", shape, spacing,
                          panels, note=note))
        print(f"  {uid} pos={is_pos} {shape} {note}", flush=True)
    ad.close()
    npos = sum(r["patient_overall"] == "1" for r in rows.values())
    per = ", ".join(f"C{v} {sum(r[f'C{v}'] == '1' for r in rows.values())}" for v in range(1, 8))
    header = lambda: ("Modality / region : CT (non-contrast), cervical spine\n"
                      f"Total scans n     : {len(rows)} studies (train.csv)\n"
                      f"Class balance     : no fracture {len(rows) - npos} / fracture {npos} "
                      f"({100 * npos / len(rows):.1f}% positive)\n"
                      f"Per vertebra (+)  : {per}\n"
                      f"{typical(scans)}\n"
                      f"Display window    : {WIN_TEXT['RSNA_CSF']}\n"
                      f"Overlay           : red box = train_bounding_boxes.csv ({len(boxes)} studies have boxes)")
    return [("RSNA_CSF", header, scans[:2], "Cervical spine fracture detection -- negatives"),
            ("RSNA_CSF", header, scans[2:], "Fracture positives: axial at the annotated box + sagittal midline")], \
        hu_win("RSNA_CSF"), -500


def rsna_ped():
    print("[RSNA_PED] reading train.csv (1.8M rows)...", flush=True)
    ad = RSNAPE()
    cases = ad.cases()
    allstudies = set()
    with open(NAS / "RSNA_PED/train.csv") as f:
        for r in csv.DictReader(f):
            allstudies.add(r["StudyInstanceUID"])
    rng = random.Random(SEED)
    neg = rng.sample(sorted(c.case_id for c in cases if c.label == 0), 2)
    pos = rng.sample(sorted(c.case_id for c in cases if c.label == 1), 2)
    scans = []
    for uid in neg + pos:
        with tempfile.TemporaryDirectory(prefix="gallery_") as t:
            img, _ = read_dicom_study(ad, uid, Path(t))
        arr = sitk.GetArrayFromImage(img)
        sp = img.GetSpacing()
        shape, spacing = meta(img)
        # axial at the main pulmonary artery level: brightest contrast-filled vessels in the upper-mid chest
        lung = lung_mask(arr)
        zl = np.nonzero(lung.sum((1, 2)) > 0.3 * lung.sum((1, 2)).max())[0]
        k = int(np.percentile(zl, 60)) if len(zl) else arr.shape[0] // 2
        _, j, _ = com(lung)
        i = arr.shape[2] // 2
        a, co, sa = views(arr, sp, k, j, i)
        kk = arr.shape[0] - 1 - k
        is_pos = uid in pos
        scans.append(Scan(uid, "POSITIVE: PE present" if is_pos else "NEGATIVE: no PE", shape, spacing, [
            Panel(*a, f"Axial z={k} (upper-mid chest, pulmonary arteries)"),
            Panel(*co, f"Coronal (y={j}); dashed = axial level", hline=kk),
            Panel(*sa, f"Sagittal midline (x={i})", hline=kk)],
            note="no clot location given (study-level label)"))
        print(f"  {uid} pos={is_pos} {shape}", flush=True)
    ad.close()
    npos = sum(c.label for c in cases)
    header = lambda: ("Modality / region : CT pulmonary angiography (CTPA), chest\n"
                      f"Total scans n     : {len(allstudies)} studies; {len(allstudies) - len(cases)} indeterminate "
                      f"excluded -> {len(cases)} used\n"
                      f"Class balance     : no PE {len(cases) - npos} / PE {npos} ({100 * npos / len(cases):.1f}% positive)\n"
                      f"{typical(scans)}\n"
                      f"Display window    : {WIN_TEXT['RSNA_PED']}\n"
                      "Note              : clots are small filling defects (dark) inside bright arteries")
    return [("RSNA_PED", header, scans[:2], "Pulmonary embolism (PE) -- negatives"),
            ("RSNA_PED", header, scans[2:], "PE positives (study-level label; clot may be on other slices)")], \
        hu_win("RSNA_PED"), -500


def picai():
    print("[PI-CAI]", flush=True)
    ad = PICAI()
    root = NAS / "PI-CAI"
    with open(root / "picai_labels/clinical_information/marksheet.csv") as f:
        rows = list(csv.DictReader(f))
    lesdir = root / "picai_labels/csPCa_lesion_delineations/human_expert/resampled"
    img_of = lambda r: root / "picai_images_extracted" / f"{r['patient_id']}_{r['study_id']}_t2w.mha"
    rng = random.Random(SEED)
    neg = rng.sample([r for r in rows if r["case_ISUP"] == "0" and img_of(r).exists()], 2)
    pos_pool = [r for r in rows if r["case_csPCa"] == "YES" and img_of(r).exists()
                and (lesdir / f"{r['patient_id']}_{r['study_id']}.nii.gz").exists()]
    pos = [rng.choice([r for r in pos_pool if r["case_ISUP"] == "2"]),
           rng.choice([r for r in pos_pool if r["case_ISUP"] in ("4", "5")])]
    scans, wins = [], {}
    for r in neg + pos:
        sid = f"{r['patient_id']}_{r['study_id']}"
        img = load(img_of(r))
        arr = sitk.GetArrayFromImage(img).astype(np.float32)
        sp = img.GetSpacing()
        shape, spacing = meta(img)
        wins[sid] = tuple(np.percentile(arr, [1, 99]))
        is_pos = r["case_csPCa"] == "YES"
        les = None
        if is_pos:
            les = to_grid(sitk.ReadImage(str(lesdir / f"{sid}.nii.gz")), img) > 0
        if les is not None and les.any():
            k = int(np.argmax(les.sum((1, 2))))
            _, _, i = com(les)
        else:
            k, i = arr.shape[0] // 2, arr.shape[2] // 2
        k = min(max(k, 2), arr.shape[0] - 3)
        z = lambda kk: (arr[kk], sp[1], sp[0])
        sa = (np.flipud(arr[:, :, i]), sp[2], sp[1])
        panels = [Panel(*z(k - 2), f"Axial z={k - 2}", crop=False), Panel(*z(k), f"Axial z={k}" + (" (largest lesion)" if is_pos else " (centre)"), crop=False),
                  Panel(*z(k + 2), f"Axial z={k + 2}", crop=False)]
        if is_pos:
            panels.append(Panel(*z(k), "Same + expert csPCa lesion contour", mask=les[k], crop=False))
        panels.append(Panel(*sa, f"Sagittal (x={i}); dashed = axial z={k}", hline=arr.shape[0] - 1 - k, crop=False))
        lab = (f"POSITIVE: csPCa, ISUP {r['case_ISUP']}" if is_pos else f"NEGATIVE: no csPCa, ISUP {r['case_ISUP']}")
        scans.append(Scan(sid, lab, shape, spacing, panels,
                          note=f"PSA {r['psa'] or 'n/a'}, prostate vol {(r['prostate_volume'] + ' mL') if r['prostate_volume'] else 'n/a'}, {r['center']}"))
        print(f"  {sid} {lab} {shape}", flush=True)
    isup = Counter(r["case_ISUP"] for r in rows)
    npos = sum(r["case_csPCa"] == "YES" for r in rows)
    header = lambda: ("Modality / region : MRI (bi-parametric), prostate -- axial T2W shown/used\n"
                      f"Total scans n     : {len(rows)} studies (marksheet.csv)\n"
                      f"Class balance     : no csPCa {len(rows) - npos} / csPCa {npos} ({100 * npos / len(rows):.1f}% pos)\n"
                      f"ISUP grades       : " + ", ".join(f"{g}: {isup[g]}" for g in sorted(isup)) + "\n"
                      f"{typical(scans)}\n"
                      f"Display window    : {WIN_TEXT['PI-CAI']}\n"
                      "Overlay           : red = human-expert csPCa lesion mask")
    return [("PI-CAI", header, scans[:2], "Clinically significant prostate cancer (csPCa) -- negatives (ISUP 0)"),
            ("PI-CAI", header, scans[2:], "csPCa positives labelled with ISUP grade")], \
        (lambda s: wins[s.sid]), None


# ----------------------------------------------------------------------------------------------- cover
COVER = [
    ("MosMedData", "CT chest", "COVID-19 severity CT-0..CT-4", "1,110", "Lung [-1350, 150]"),
    ("PANORAMA", "CT abdomen (contrast)", "PDAC vs non-PDAC", "2,238", "Soft tissue [-150, 250]"),
    ("RSNA_CSF", "CT cervical spine", "Any fracture; C1-C7 multi-label", "2,019", "Bone [-500, 1300]"),
    ("RSNA_PED", "CT pulmonary angiography", "PE present vs absent", "7,279 (7,122 used)", "PE [-250, 450]"),
    ("PI-CAI", "MRI prostate (T2W)", "csPCa yes/no; ISUP 0-5", "1,500", "1st-99th percentile"),
]


def cover(pdf):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.05, 0.86, "Datasets Visual Guide", fontsize=34, weight="bold")
    fig.text(0.05, 0.80, "Five 3D medical-imaging datasets used to benchmark SPECTRE, CT-FM and TAP-CT", fontsize=15, color="#444")
    ax = fig.add_axes([0.05, 0.25, 0.9, 0.45])
    ax.axis("off")
    t = ax.table(cellText=[list(r) for r in COVER],
                 colLabels=["Dataset", "Modality / region", "Task(s)", "Scans", "Display window (HU)"],
                 colWidths=[0.14, 0.22, 0.28, 0.16, 0.20], loc="upper left", cellLoc="left", colLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(13)
    t.scale(1, 2.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#c8d0db")
        if r == 0:
            cell.set_facecolor("#e3e9f1")
            cell.set_text_props(weight="bold")
    fig.text(0.05, 0.12,
             "How to read the pages: each dataset has 2 pages (negatives, then positives). Each row is one scan with its ID, "
             "label, original (X, Y, Z) shape and voxel spacing.\nAll volumes are reoriented to LPS and drawn in radiological "
             "convention (patient right = image left), in millimetres so thick slices keep their true proportions.\n"
             "Red contours/boxes = expert annotations where they exist; yellow dashed line = level of the axial slice.",
             fontsize=11, color="#333", va="top")
    fig.savefig(PAGES / "00_cover.png", dpi=DPI)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    t0 = time.time()
    PAGES.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT / "DATASETS_VISUAL_GUIDE.pdf"
    with PdfPages(pdf_path) as pdf:
        cover(pdf)
        page = 1
        for fn in (mosmed, panorama, rsna_csf, rsna_ped, picai):
            ts = time.time()
            pages, win_fn, crop_thr = fn()
            for ab, (ds, header, scans, sub) in zip("AB", pages):
                render_page(pdf, f"{page:02d}_{ds}_{ab}.png", ds, header(), scans, win_fn, crop_thr, sub)
                page += 1
            print(f"  ({time.time() - ts:.0f}s)", flush=True)
        d = pdf.infodict()
        d["Title"] = "Datasets Visual Guide"
    print(f"\nPDF: {pdf_path}  ({pdf_path.stat().st_size / 1e6:.2f} MB)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
