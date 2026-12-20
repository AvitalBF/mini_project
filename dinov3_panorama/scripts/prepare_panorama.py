"""Stream PANORAMA CTs from the read-only NAS zips and cache pancreas-ROI axial slices (uint8, 256x256).

Run (from dinov3_panorama/):
  OMP_NUM_THREADS=2 nice -n 10 python scripts/prepare_panorama.py            # all 2,238 studies (resume-safe)
  OMP_NUM_THREADS=2 nice -n 10 python scripts/prepare_panorama.py --smoke    # 5 manual PDAC + 5 non-PDAC

I/O: the NAS (CIFS) gives ~12 MB/s on one stream and parallel streams only split that bandwidth, so each
batch_*.zip is opened once and read in archive order by the main process; gzip decode + ROI processing run in
2 worker processes so they overlap with the reads. A study is skipped if cache_meta/<id>.json exists with the same
ROI settings (resume after interruption).

ROI: ONLY the TotalSegmentator pancreas mask (label 7) defines it (never ground truth): square x-y box around the
pancreas bbox + 40% margin per side, at least 180 mm wide, padded with -125 HU; z = pancreas z-range +/- 2 slices.
Fallback when TS pancreas is missing or < 100 voxels: central 50% x-y box + central 40% z-range (logged).
Volumes are reoriented to RAS first; slices are stored in radiological view (anterior up, patient right on left).
Window [-125, 225] HU -> [0, 1] -> 256x256 bilinear -> uint8.  lesion_px = PDAC-lesion (label 1) pixels in the
256x256 ROI slice (nearest), so it is comparable across in-plane resolutions.

Slice labels: non-PDAC -> 0; manual-mask PDAC: lesion_px >= 25 -> 1, 0 -> 0, 1-24 -> -1 (excluded);
automatic-mask PDAC -> -1 (AI masks are not trusted for slice supervision; still scored at scan level).
Outputs: cache_slices/<id>.npy, cache_meta/<id>.json, splits/panorama_slices.csv, splits/panorama_studies.csv
"""
import argparse
import gzip
import json
import re
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image

from common import CACHE, LABELS, LESION_ID, META, PANCREAS_ID, PANO, SPLITS_DIR, TS_DIR

MARGIN = 0.40
MIN_SIDE_MM = 180.0
Z_CONTEXT = 2
MIN_PANCREAS_VOX = 100
HU_MIN, HU_MAX = -125.0, 225.0
OUT_SIZE = 256
MIN_POS_PX = 25
ROI_VERSION = f"m{MARGIN}_s{MIN_SIDE_MM}_z{Z_CONTEXT}_w{HU_MIN}_{HU_MAX}_n{OUT_SIZE}_v1"
WORKERS = 2
MEMBER_RE = re.compile(r"^(?:.*/)?(\d+_\d+)_0000\.nii\.gz$")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_ras(arr, affine):
    t = nib.orientations.ornt_transform(nib.orientations.io_orientation(affine), nib.orientations.axcodes2ornt("RAS"))
    return nib.orientations.apply_orientation(arr, t), t


def crop2d(a, x0, x1, y0, y1, fill):
    """a[x0:x1, y0:y1] with out-of-range filled; returns float32."""
    out = np.full((x1 - x0, y1 - y0), fill, dtype=np.float32)
    sx0, sx1, sy0, sy1 = max(x0, 0), min(x1, a.shape[0]), max(y0, 0), min(y1, a.shape[1])
    if sx1 > sx0 and sy1 > sy0:
        out[sx0 - x0:sx1 - x0, sy0 - y0:sy1 - y0] = a[sx0:sx1, sy0:sy1]
    return out


def view(a2d):
    """RAS (x, y) slice -> radiological view: rows = anterior at top, cols = patient right on the left."""
    return np.ascontiguousarray(a2d.T[::-1, ::-1])


def resize(a, resample):
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((OUT_SIZE, OUT_SIZE), resample=resample))


def process(sid, mask_type, raw):
    t0 = time.time()
    try:
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        del raw
        hu_raw = np.asarray(img.dataobj.get_unscaled())
        slope, inter = img.dataobj.slope, img.dataobj.inter
        shape, aff, zooms = img.shape, img.affine, img.header.get_zooms()[:3]
        codes = "".join(nib.aff2axcodes(aff))
        gt = nib.load(LABELS / f"{mask_type}_labels" / f"{sid}.nii.gz")
        assert gt.shape == shape, f"GT shape {gt.shape} != CT {shape}"
        gt = np.asanyarray(gt.dataobj) == LESION_ID
        tsp = TS_DIR / f"{sid}.nii.gz"
        pan = None
        if tsp.exists():
            ts = nib.load(tsp)
            assert ts.shape == shape, f"TS shape {ts.shape} != CT {shape}"
            pan = np.asanyarray(ts.dataobj) == PANCREAS_ID
        hu_raw, t = to_ras(hu_raw, aff)
        gt, _ = to_ras(gt, aff)
        if pan is not None:
            pan, _ = to_ras(pan, aff)
        rz = np.empty(3)
        for i in range(3):
            rz[int(t[i, 0])] = zooms[i]
        dx, dy, dz = (float(v) for v in rz)
        nx, ny, nz = hu_raw.shape

        fallback = ""
        if pan is None:
            fallback = "no_totalseg_output"
        elif pan.sum() < MIN_PANCREAS_VOX:
            fallback = f"totalseg_pancreas_{int(pan.sum())}_vox"
        if not fallback:
            xs, ys, zs = (np.where(pan.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1)))
            cx, cy = (xs[0] + xs[-1] + 1) / 2, (ys[0] + ys[-1] + 1) / 2
            w_mm, h_mm = (xs[-1] + 1 - xs[0]) * dx, (ys[-1] + 1 - ys[0]) * dy
            side_mm = max(max(w_mm, h_mm) * (1 + 2 * MARGIN), MIN_SIDE_MM)
            hx, hy = side_mm / 2 / dx, side_mm / 2 / dy
            x0, x1, y0, y1 = int(round(cx - hx)), int(round(cx + hx)), int(round(cy - hy)), int(round(cy + hy))
            z0, z1 = max(0, zs[0] - Z_CONTEXT), min(nz - 1, zs[-1] + Z_CONTEXT)
        else:
            x0, x1, y0, y1 = int(nx * 0.25), int(nx * 0.75), int(ny * 0.25), int(ny * 0.75)
            z0, z1 = int(nz * 0.30), int(np.ceil(nz * 0.70)) - 1
            side_mm = float((x1 - x0) * dx)

        fill_raw = (HU_MIN - inter) / slope if slope else HU_MIN
        imgs, les_px = [], []
        for z in range(z0, z1 + 1):
            hu = crop2d(hu_raw[:, :, z], x0, x1, y0, y1, fill_raw) * slope + inter
            w = (np.clip(hu, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
            imgs.append(np.clip(np.rint(resize(view(w), Image.BILINEAR) * 255), 0, 255).astype(np.uint8))
            les = resize(view(crop2d(gt[:, :, z], x0, x1, y0, y1, 0)), Image.NEAREST) > 0.5
            les_px.append(int(les.sum()))
        les_tot = int(gt.sum())
        inside = int(gt[max(x0, 0):max(x1, 0), max(y0, 0):max(y1, 0), z0:z1 + 1].sum())
        arr = np.stack(imgs)
        del hu_raw, gt, pan, img
        tmp = CACHE / f"{sid}.tmp.npy"
        np.save(tmp, arr)
        tmp.rename(CACHE / f"{sid}.npy")
        meta = {"study_id": sid, "roi_version": ROI_VERSION, "n_slices": len(imgs), "z0": int(z0), "z1": int(z1),
                "fallback": fallback, "box": [x0, x1, y0, y1], "side_mm": round(side_mm, 1),
                "spacing": [round(dx, 4), round(dy, 4), round(dz, 4)], "shape_ras": [nx, ny, nz], "orig_axcodes": codes,
                "lesion_vox": les_tot, "lesion_vox_in_roi": inside, "lesion_px": les_px, "secs": round(time.time() - t0, 1)}
        tmpj = META / f"{sid}.tmp.json"
        tmpj.write_text(json.dumps(meta))
        tmpj.rename(META / f"{sid}.json")
        return meta
    except Exception as e:  # never stop the run for one study
        return {"study_id": sid, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


def done(sid):
    p = META / f"{sid}.json"
    if not p.exists() or not (CACHE / f"{sid}.npy").exists():
        return False
    try:
        return json.loads(p.read_text()).get("roi_version") == ROI_VERSION
    except json.JSONDecodeError:
        return False


def build_tables(split, smoke_ids=None):
    metas = []
    for sid in split.study_id:
        p = META / f"{sid}.json"
        if (smoke_ids is None or sid in smoke_ids) and p.exists():
            metas.append(json.loads(p.read_text()))
    st = split.set_index("study_id")
    srows, rows = [], []
    for m in metas:
        r = st.loc[m["study_id"]]
        srows.append({"study_id": m["study_id"], "patient": r.patient, "split": r.split, "scan_label": int(r.scan_label),
                      "mask_type": r.mask_type, "scanner": r.scanner, "n_slices": m["n_slices"], "z0": m["z0"],
                      "z1": m["z1"], "fallback": m["fallback"], "side_mm": m["side_mm"], "dx": m["spacing"][0],
                      "dz": m["spacing"][2], "orig_axcodes": m["orig_axcodes"], "lesion_vox": m["lesion_vox"],
                      "lesion_vox_in_roi": m["lesion_vox_in_roi"]})
        for k, lp in enumerate(m["lesion_px"]):
            if r.scan_label == 0:
                lab = 0
            elif r.mask_type == "manual":
                lab = 1 if lp >= MIN_POS_PX else (0 if lp == 0 else -1)
            else:
                lab = -1
            rows.append({"study_id": m["study_id"], "patient": r.patient, "split": r.split, "mask_type": r.mask_type,
                         "scan_label": int(r.scan_label), "z_idx": m["z0"] + k, "k": k, "n_slices": m["n_slices"],
                         "lesion_px": lp, "slice_label": lab})
    return pd.DataFrame(srows), pd.DataFrame(rows)


def coverage_report(studies):
    mp = studies[(studies.scan_label == 1) & (studies.mask_type == "manual") & (studies.lesion_vox > 0)]
    if not len(mp):
        return "no manual PDAC studies"
    pooled = mp.lesion_vox_in_roi.sum() / mp.lesion_vox.sum()
    per = mp.lesion_vox_in_roi / mp.lesion_vox
    return (f"manual-PDAC lesion voxels inside TS-pancreas ROI: pooled {100 * pooled:.1f}% | per-study median "
            f"{100 * per.median():.1f}%, min {100 * per.min():.1f}% | studies < 95%: {(per < 0.95).sum()}/{len(mp)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(SPLITS_DIR / "panorama_split.csv", dtype={"patient": str})
    mtype = dict(zip(split.study_id, split.mask_type))

    zips = sorted(PANO.glob("batch_*.zip"))
    plan = []  # (zip path, ZipInfo, sid) in archive order
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for info in z.infolist():
                m = MEMBER_RE.match(info.filename)
                if m and m.group(1) in mtype:
                    plan.append((zp, info, m.group(1)))
    assert len({p[2] for p in plan}) == len(split), "some studies missing from the zips"

    smoke_ids = None
    if args.smoke:  # first 5 manual PDAC + first 5 non-PDAC in archive order of batch_1 (fast to reach)
        lab = dict(zip(split.study_id, split.stratum))
        first = [p for p in plan if p[0] == zips[0]]
        pick = [p for p in first if lab[p[2]] == "manual_pdac"][:5] + [p for p in first if lab[p[2]] == "non_pdac"][:5]
        pick_ids = {p[2] for p in pick}
        if "100002_00001" in {p[2] for p in first}:  # manual PDAC whose TS pancreas is empty -> exercises fallback
            pick_ids.add("100002_00001")
        plan = [p for p in plan if p[2] in pick_ids]
        smoke_ids = pick_ids

    todo = [p for p in plan if not done(p[2])]
    total_bytes = sum(p[1].compress_size for p in todo)
    log(f"{len(plan)} studies planned, {len(plan) - len(todo)} already cached (ROI {ROI_VERSION}), {len(todo)} to do "
        f"({total_bytes / 1e9:.1f} GB compressed from NAS)")
    t0, read_bytes, n_ok, errors, fallbacks, unreadable = time.time(), 0, 0, [], [], []
    pending = []

    def drain(block_until):
        nonlocal n_ok
        while len(pending) > block_until:
            fut = pending.pop(0)
            m = fut.result()
            if "error" in m:
                errors.append(m)
                log(f"  FAIL {m['study_id']}: {m['error']}")
            else:
                n_ok += 1
                if m["fallback"]:
                    fallbacks.append((m["study_id"], m["fallback"]))
                    log(f"  FALLBACK {m['study_id']}: {m['fallback']} -> central box, {m['n_slices']} slices")

    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        cur_zip, z = None, None
        for i, (zp, info, sid) in enumerate(todo, 1):
            if zp != cur_zip:
                if z is not None:
                    z.close()
                z, cur_zip = zipfile.ZipFile(zp), zp
                log(f"opened {zp.name}")
            raw = None
            for attempt in range(2):  # sequential NAS read (the bottleneck); retry once on a read/inflate error
                try:
                    raw = z.read(info)
                    break
                except Exception as e:  # e.g. 100189_00001: corrupt deflate stream in batch_1.zip (also failed TS)
                    err = f"{type(e).__name__}: {e}"
            read_bytes += info.compress_size
            if raw is None:
                unreadable.append({"study_id": sid, "zip": zp.name, "member": info.filename, "error": err})
                log(f"  UNREADABLE {sid} in {zp.name}: {err} -> skipped (logged in splits/unreadable_studies.csv)")
                continue
            pending.append(ex.submit(process, sid, mtype[sid], raw))
            del raw
            drain(WORKERS + 1)  # bounded memory: at most ~3 raw scans in flight
            if i % 25 == 0 or i == len(todo) or args.smoke:
                el = time.time() - t0
                rate = read_bytes / el
                eta = (total_bytes - read_bytes) / max(rate, 1) / 3600
                log(f"[{i}/{len(todo)}] {sid} | ok {n_ok} fail {len(errors)} fallback {len(fallbacks)} | "
                    f"{rate / 1e6:.1f} MB/s | elapsed {el / 3600:.2f} h | ETA {eta:.2f} h")
        if z is not None:
            z.close()
        drain(0)

    known = SPLITS_DIR / "unreadable_studies.csv"
    if unreadable:
        prev = pd.read_csv(known) if known.exists() else pd.DataFrame(columns=["study_id"])
        pd.concat([prev[~prev.study_id.isin([u["study_id"] for u in unreadable])], pd.DataFrame(unreadable)]).to_csv(
            known, index=False)
    n_unreadable = len(pd.read_csv(known)) if known.exists() else 0
    studies, slices = build_tables(split, smoke_ids)
    sfx = "_smoke" if args.smoke else ""
    studies.to_csv(SPLITS_DIR / f"panorama_studies{sfx}.csv", index=False)
    slices.to_csv(SPLITS_DIR / f"panorama_slices{sfx}.csv", index=False)
    log(f"done: {n_ok} processed now, {len(errors)} failed, {len(fallbacks)} fallbacks this run | tables: "
        f"{len(studies)} studies, {len(slices)} slices (label 1: {(slices.slice_label == 1).sum()}, "
        f"0: {(slices.slice_label == 0).sum()}, -1: {(slices.slice_label == -1).sum()})")
    log(coverage_report(studies))
    if not args.smoke and len(studies) + n_unreadable != len(split):
        log(f"WARNING: only {len(studies)}/{len(split)} studies cached ({n_unreadable} unreadable) -- rerun to resume")
        sys.exit(1)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
