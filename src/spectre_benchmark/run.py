#!/usr/bin/env python
"""SPECTRE-only extraction + linear-probe evaluation for one dataset (no fusion, no other models).

    cd /workspace/src && python -m spectre_benchmark.run --dataset RSNA_CSF --limit 5 --resume

Model, preprocessing and embedding are imported unchanged from extract_spectre.py:
  HU [-1000,1000]->[0,1] clip, RAS, 0.5x0.5x1.0 mm, pad/crop 512x512x256, 4x4x4 grid of 128x128x64 crops,
  SPECTRE-Large backbone + feature combiner, combiner CLS token. MRI (PI-CAI) swaps only the HU step for
  0.5/99.5-percentile scaling.

Scans are materialized one at a time into /tmp/spectre_bench_<ds>_*/ (deleted in try/finally; the next
scan is prefetched by one background thread while the GPU works on the current one).
Checkpoint every --save-every scans (atomic write); --resume skips case_ids already in the checkpoint.
Unreadable scans are appended to failed_scans.log and skipped; a later --resume run retries them.
"""

from __future__ import annotations

import argparse
import shutil
import signal
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # /workspace/src

import numpy as np
import torch
from monai.transforms import (Compose, EnsureChannelFirst, EnsureType, LoadImage, Orientation,
                              ResizeWithPadOrCrop, ScaleIntensityRangePercentiles, Spacing)

import extract_spectre as es
from spectre_benchmark.datasets import ADAPTERS, Adapter, Case
from spectre_benchmark.evaluate import run_eval

OUT_ROOT = Path("/workspace/outputs/spectre_benchmark")
RES_ROOT = Path("/workspace/results/spectre_benchmark")
TMP_ROOT = Path("/tmp")


def build_preprocess(device: torch.device, intensity: str) -> Compose:
    if intensity == "hu":
        return es.build_preprocess(device)  # the exact MosMedData transform chain
    return Compose([
        LoadImage(image_only=True),
        EnsureChannelFirst(),
        EnsureType(dtype=torch.float32, device=device),
        ScaleIntensityRangePercentiles(lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        Orientation(axcodes="RAS"),
        Spacing(pixdim=es.SPACING, mode="bilinear"),
        ResizeWithPadOrCrop(spatial_size=es.ROI),
    ])


def prep_tag(intensity: str) -> str:
    base = es.prep_tag(None)
    return base if intensity == "hu" else base.replace(f"hu{es.HU_MIN}_{es.HU_MAX}", "mri_pct0.5_99.5")


def class_interleaved(cases: list[Case]) -> list[Case]:
    """Deterministic order: each class sorted by id, then round-robin, so --limit N covers all classes."""
    by = {}
    for c in sorted(cases, key=lambda c: c.case_id):
        by.setdefault(c.label, []).append(c)
    out, queues = [], [by[k] for k in sorted(by)]
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def load_ckpt(path: Path, tag: str) -> list[dict]:
    d = np.load(path, allow_pickle=False)
    if str(d["model_id"]) != es.MODEL_ID or str(d["preprocessing"]) != tag:
        raise SystemExit(f"{path} was made with {d['model_id']} / {d['preprocessing']}; refusing to mix.")
    return [dict(emb=e, label=int(l), cid=str(c), group=str(g), shape=list(s))
            for e, l, c, g, s in zip(d["embeddings"], d["labels"], d["case_ids"], d["groups"], d["input_shapes"])]


def save_ckpt(path: Path, rows: list[dict], ad: Adapter, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,
             embeddings=np.stack([r["emb"] for r in rows]).astype(np.float32),
             labels=np.array([r["label"] for r in rows], dtype=np.int64),
             case_ids=np.array([r["cid"] for r in rows]),
             groups=np.array([r["group"] for r in rows]),
             input_shapes=np.array([r["shape"] for r in rows], dtype=np.int64),
             class_names=np.array(ad.class_names), dataset=ad.name, task=ad.task, modality=ad.modality,
             model_id=es.MODEL_ID, preprocessing=tag)
    tmp.replace(path)


def materialize(ad: Adapter, case: Case):
    """Runs in the prefetch thread. Always returns (tmpdir, path|None, exc|None); caller owns tmpdir."""
    tmpdir = Path(tempfile.mkdtemp(prefix=f"spectre_bench_{ad.name}_", dir=TMP_ROOT))
    t0 = time.perf_counter()
    try:
        return tmpdir, ad.materialize(case, tmpdir), None, time.perf_counter() - t0
    except Exception as ex:  # noqa: BLE001 -- reported per scan by the caller
        return tmpdir, None, ex, time.perf_counter() - t0


def verify(npz: Path, ad: Adapter) -> None:
    d = np.load(npz, allow_pickle=False)
    E, ids = d["embeddings"], d["case_ids"]
    truth = {c.case_id: c.label for c in ad.cases()}
    bad = [c for c, l in zip(ids, d["labels"]) if truth.get(str(c)) != int(l)]
    print(f"[verify] embeddings {E.shape} {E.dtype}; finite={bool(np.isfinite(E).all())}; "
          f"unique ids={len(set(ids.tolist())) == len(ids)}; label mismatches vs source table={len(bad)}; "
          f"|e| range=[{np.linalg.norm(E, axis=1).min():.1f}, {np.linalg.norm(E, axis=1).max():.1f}]")
    if bad or not np.isfinite(E).all() or len(set(ids.tolist())) != len(ids):
        raise SystemExit(f"[verify] FAILED for {npz}: mismatched={bad[:5]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--limit", type=int, default=None, help="process only the first N cases (class-interleaved order)")
    ap.add_argument("--resume", action="store_true", help="continue from an existing checkpoint")
    ap.add_argument("--overwrite", action="store_true", help="discard an existing checkpoint (asks nothing!)")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--intensity", choices=["auto", "hu", "mri_percentile"], default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--max-crops-per-forward", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()

    # turn SIGTERM into an exception so every finally (temp cleanup, checkpoint) still runs
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))

    ad: Adapter = ADAPTERS[args.dataset]()
    intensity = ad.intensity if args.intensity == "auto" else args.intensity
    tag = prep_tag(intensity)
    out_dir, res_dir = OUT_ROOT / ad.name, RES_ROOT / ad.name
    npz, failed_log = out_dir / "spectre_embeddings.npz", out_dir / "failed_scans.log"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.eval_only:
        extract(args, ad, intensity, tag, npz, failed_log)
    ad.close()
    if npz.exists():
        verify(npz, ad)
        if not args.skip_eval:
            run_eval(npz, res_dir, folds=args.folds, repeats=args.repeats)


def extract(args, ad: Adapter, intensity: str, tag: str, npz: Path, failed_log: Path) -> None:
    cases = class_interleaved(ad.cases())
    counts = {ad.class_names[k]: sum(c.label == k for c in cases) for k in range(len(ad.class_names))}
    print(f"[data] {ad.name} ({ad.modality}, {ad.fmt}): {len(cases)} cases {counts}; task = {ad.task}")
    if args.limit:
        cases = cases[: args.limit]

    if npz.exists() and not (args.resume or args.overwrite):
        raise SystemExit(f"{npz} exists: pass --resume to continue it or --overwrite to discard it.")
    rows = load_ckpt(npz, tag) if (npz.exists() and args.resume) else []
    done = {r["cid"] for r in rows}
    todo = [c for c in cases if c.case_id not in done]
    print(f"[resume] {len(done)} in checkpoint; {len(todo)} to process; intensity={intensity}", flush=True)
    if not todo:
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        print(f"[device] {torch.cuda.get_device_name()} free={torch.cuda.mem_get_info()[0]/2**30:.1f}GiB")
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp] if device.type == "cuda" else None
    pre, pre_cpu = build_preprocess(device, intensity), build_preprocess(torch.device("cpu"), intensity)
    model = es.load_model(device)
    print(f"[model] {es.MODEL_ID} amp={amp}", flush=True)

    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(materialize, ad, todo[0])
    new, times, n_failed = 0, [], 0
    try:
        for i, case in enumerate(todo, 1):
            tmpdir, path, err, t_io = fut.result()
            fut = pool.submit(materialize, ad, todo[i]) if i < len(todo) else None  # prefetch next
            try:
                if err is not None:
                    raise err
                t0 = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                try:
                    x = pre(str(path))
                except RuntimeError as ex:
                    if device.type != "cuda":
                        raise
                    print(f"    {case.case_id}: GPU preprocessing failed ({type(ex).__name__}), retrying on CPU", flush=True)
                    torch.cuda.empty_cache()
                    x = pre_cpu(str(path))
                crops, grid = es.to_crops(x)
                e = es.embed(model, crops, grid, device, amp, args.max_crops_per_forward).cpu().numpy()
                if not np.isfinite(e).all():
                    raise RuntimeError("non-finite embedding")
                if rows and e.shape != rows[0]["emb"].shape:
                    raise RuntimeError(f"embedding shape {e.shape} != {rows[0]['emb'].shape}")
                dt = time.perf_counter() - t0
            except Exception as ex:  # noqa: BLE001 -- log, skip, keep going
                n_failed += 1
                msg = f"{time.strftime('%F %T')}\t{case.case_id}\t{type(ex).__name__}: {ex}"
                with open(failed_log, "a") as f:
                    f.write(msg + "\n" + "".join(traceback.format_exception(ex)[-3:]).replace("\n", "\n\t") + "\n")
                print(f"[{i}/{len(todo)}] {case.case_id} FAILED: {type(ex).__name__}: {ex}", flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

            rows.append(dict(emb=e, label=case.label, cid=case.case_id, group=case.group, shape=list(x.shape[1:])))
            times.append(max(dt, t_io))  # I/O overlaps compute via prefetch
            new += 1
            mem = f" peakVRAM={torch.cuda.max_memory_allocated()/2**30:.1f}GiB" if device.type == "cuda" else ""
            print(f"[{i}/{len(todo)}] {case.case_id} y={case.label} in={tuple(x.shape[1:])} grid={grid} "
                  f"x[min,max,mean]=[{float(x.min()):.2f},{float(x.max()):.2f},{float(x.mean()):.3f}] "
                  f"emb={e.shape} |e|={np.linalg.norm(e):.1f} io={t_io:.1f}s gpu={dt:.1f}s{mem} "
                  f"ETA={np.mean(times) * (len(todo) - i) / 3600:.2f}h", flush=True)
            if new % args.save_every == 0:
                save_ckpt(npz, rows, ad, tag)
                print(f"[checkpoint] {len(rows)} -> {npz}", flush=True)
    finally:
        if fut is not None:  # interrupted with a prefetched scan on disk
            fut.cancel() or shutil.rmtree(fut.result()[0], ignore_errors=True)
        pool.shutdown(wait=True)
        if rows:
            save_ckpt(npz, rows, ad, tag)
        print(f"[done] {len(rows)} embeddings in {npz} ({new} new, failed={n_failed}, "
              f"{np.mean(times) if times else float('nan'):.1f}s/scan)", flush=True)


if __name__ == "__main__":
    main()
