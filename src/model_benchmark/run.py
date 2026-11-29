#!/usr/bin/env python
"""CT-FM + TAP-CT extraction (one NAS read per scan, both models) + linear probe + SPECTRE comparison.

    cd /workspace/src && python -m model_benchmark.run --dataset RSNA_CSF --limit 5 --resume

Pipeline (lossless speedups only; preprocessing / resolution / precision identical to extract_ct_fm.py and
extract_tap_ct.py, see model_benchmark/models.py):
  producers (--workers threads, each with its own adapter copy + zip handles):
      NAS -> /tmp/model_bench_<ds>_*/ (dataset loader from spectre_benchmark.datasets, read once)
      -> CT-FM MONAI preprocessing (CPU, as in the original) + TAP-CT SimpleITK volume load (CPU)
      -> temp dir deleted in finally (before the scan even reaches the GPU)
  bounded window: at most --inflight scans submitted-but-not-consumed (RAM and /tmp stay bounded:
      /tmp holds <= --workers scans, RAM <= --inflight + 1 preprocessed scans)
  consumer (main thread, GPU, both models resident): CT-FM fp16 autocast -> TAP-CT fp32, torch.inference_mode.
Scans are consumed strictly in the deterministic class-interleaved order used for SPECTRE (same case order ->
same StratifiedGroupKFold folds). --workers 0 = fully sequential reference mode (used by the smoke test).
Checkpoint both .npz every --save-every scans (atomic); --resume skips case_ids present in both checkpoints.
Unreadable scans -> failed_scans.log (both-or-neither: a scan is stored only if both models succeed).
"""

from __future__ import annotations

import argparse
import copy
import glob
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # /workspace/src

import numpy as np
import torch

from model_benchmark import models as M
from model_benchmark.evaluate import eval_npz, write_comparison
from spectre_benchmark.datasets import ADAPTERS, Adapter, Case
from spectre_benchmark.run import class_interleaved, verify

OUT_ROOT = Path("/workspace/outputs/model_benchmark")
RES_ROOT = Path("/workspace/results/model_benchmark")
TMP_ROOT = Path("/tmp")


class Loader:
    """Thread-safe producer: each worker thread gets its own adapter copy (own zip handles) and transform chain."""

    def __init__(self, ad: Adapter, intensity: str):
        self.ad, self.intensity, self.local = ad, intensity, threading.local()
        self.copies: list[Adapter] = []
        self.lock = threading.Lock()

    def _thread_state(self):
        if not hasattr(self.local, "ad"):
            a = copy.copy(self.ad)  # shares the (read-only) member index, not the open file handles
            if hasattr(a, "_zip"):
                a._zip = None
            if hasattr(a, "_zips"):
                a._zips = {}
            self.local.ad, self.local.pre = a, M.ctfm_preprocess(self.intensity)
            with self.lock:
                self.copies.append(a)
        return self.local.ad, self.local.pre

    def __call__(self, case: Case) -> dict:
        ad, pre = self._thread_state()
        tmpdir = Path(tempfile.mkdtemp(prefix=f"model_bench_{ad.name}_", dir=TMP_ROOT))
        t0 = time.perf_counter()
        try:
            path = ad.materialize(case, tmpdir)
            t1 = time.perf_counter()
            x = pre(str(path))
            x = x.as_tensor() if hasattr(x, "as_tensor") else x
            vol = M.tap_volume(path, self.intensity)
            return dict(x=x, vol=vol, t_nas=t1 - t0, t_cpu=time.perf_counter() - t1, err=None)
        except Exception as ex:  # noqa: BLE001 -- reported per scan by the consumer
            return dict(err=ex, t_nas=time.perf_counter() - t0, t_cpu=0.0)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def close(self):
        for a in self.copies:
            a.close()


def load_ckpt(path: Path, model_id: str, tag: str) -> dict[str, dict]:
    d = np.load(path, allow_pickle=False)
    if str(d["model_id"]) != model_id or str(d["preprocessing"]) != tag:
        raise SystemExit(f"{path} was made with {d['model_id']} / {d['preprocessing']}; refusing to mix.")
    return {str(c): dict(emb=e, label=int(l), cid=str(c), group=str(g), shape=list(s))
            for e, l, c, g, s in zip(d["embeddings"], d["labels"], d["case_ids"], d["groups"], d["input_shapes"])}


def save_ckpt(path: Path, rows: list[dict], ad: Adapter, model_id: str, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,
             embeddings=np.stack([r["emb"] for r in rows]).astype(np.float32),
             labels=np.array([r["label"] for r in rows], dtype=np.int64),
             case_ids=np.array([r["cid"] for r in rows]),
             groups=np.array([r["group"] for r in rows]),
             input_shapes=np.array([r["shape"] for r in rows], dtype=np.int64),
             class_names=np.array(ad.class_names), dataset=ad.name, task=ad.task, modality=ad.modality,
             model_id=model_id, preprocessing=tag)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--limit", type=int, default=None, help="first N cases (class-interleaved order)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="discard existing checkpoints")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--workers", type=int, default=3, help="producer threads (0 = sequential reference mode)")
    ap.add_argument("--inflight", type=int, default=4, help="max scans submitted but not yet consumed")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--res-root", type=Path, default=RES_ROOT)
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))

    ad: Adapter = ADAPTERS[args.dataset]()
    intensity = ad.intensity  # "hu" for CT, "mri_percentile" for PI-CAI
    tags = M.prep_tags(intensity)
    out_dir, res_dir = args.out_root / ad.name, args.res_root / ad.name
    npz = {"ct_fm": out_dir / "ct_fm_embeddings.npz", "tap_ct": out_dir / "tap_ct_embeddings.npz"}
    ids = {"ct_fm": M.CTFM_ID, "tap_ct": M.TAP_ID}
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.eval_only:
        extract(args, ad, intensity, tags, npz, ids, out_dir / "failed_scans.log")
    ad.close()
    if all(p.exists() for p in npz.values()):
        for p in npz.values():
            verify(p, ad)
        if not args.skip_eval:
            for k, p in npz.items():
                eval_npz(p, res_dir / f"{k}_eval.json")
            write_comparison(ad.name, res_dir)


def extract(args, ad, intensity, tags, npz, ids, failed_log) -> None:
    cases = class_interleaved(ad.cases())
    order = {c.case_id: i for i, c in enumerate(cases)}
    counts = {ad.class_names[k]: sum(c.label == k for c in cases) for k in range(len(ad.class_names))}
    print(f"[data] {ad.name} ({ad.modality}): {len(cases)} cases {counts}; task = {ad.task}; intensity={intensity}")
    if args.limit:
        cases = cases[: args.limit]

    exists = [p for p in npz.values() if p.exists()]
    if exists and not (args.resume or args.overwrite):
        raise SystemExit(f"{exists} exist: pass --resume to continue or --overwrite to discard.")
    rows = {k: {} for k in npz}
    if args.resume:
        rows = {k: (load_ckpt(p, ids[k], tags[k]) if p.exists() else {}) for k, p in npz.items()}
        common = set(rows["ct_fm"]) & set(rows["tap_ct"])  # both-or-neither
        rows = {k: {c: r for c, r in v.items() if c in common} for k, v in rows.items()}
    todo = [c for c in cases if c.case_id not in rows["ct_fm"]]
    print(f"[resume] {len(rows['ct_fm'])} in checkpoint; {len(todo)} to process; "
          f"workers={args.workers} inflight={args.inflight}", flush=True)
    if not todo:
        return

    device = torch.device("cuda")
    print(f"[device] {torch.cuda.get_device_name()} free={torch.cuda.mem_get_info()[0]/2**30:.1f}GiB")
    models = M.Models(device)
    print(f"[models] {M.CTFM_ID} (fp16 autocast) + {M.TAP_ID} (fp32, SDPA, {M.TAP_POOL}) resident; "
          f"weights VRAM={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
    for k, t in tags.items():
        print(f"[prep] {k}: {t}")

    def save_all():
        for k in npz:
            rs = sorted(rows[k].values(), key=lambda r: order[r["cid"]])
            if rs:
                save_ckpt(npz[k], rs, ad, ids[k], tags[k])

    loader = Loader(ad, intensity)
    pool = ThreadPoolExecutor(max_workers=args.workers) if args.workers > 0 else None
    pending: deque = deque()
    it = iter(todo)

    def fill():
        while pool is not None and len(pending) < args.inflight:
            c = next(it, None)
            if c is None:
                return
            pending.append((c, pool.submit(loader, c)))

    new = n_failed = 0
    peak_vram, t_start, gpu_times = 0.0, time.perf_counter(), []
    try:
        fill()
        for i in range(1, len(todo) + 1):
            if pool is None:
                case = next(it)
                res = loader(case)
            else:
                case, fut = pending.popleft()
                res = fut.result()
                fill()
            try:
                if res["err"] is not None:
                    raise res["err"]
                ctfm_shape = list(res["x"].shape[1:])
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                e1 = models.embed_ctfm(res["x"])
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                e2, tap_shape = models.embed_tap(res["vol"])
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                for k, e in (("ct_fm", e1), ("tap_ct", e2)):
                    if not np.isfinite(e).all():
                        raise RuntimeError(f"{k}: non-finite embedding")
                    if rows[k] and e.shape != next(iter(rows[k].values()))["emb"].shape:
                        raise RuntimeError(f"{k}: embedding shape {e.shape} differs from checkpoint")
            except Exception as ex:  # noqa: BLE001 -- log, skip, keep going
                n_failed += 1
                with open(failed_log, "a") as f:
                    f.write(f"{time.strftime('%F %T')}\t{case.case_id}\t{type(ex).__name__}: {ex}\n\t" +
                            "".join(traceback.format_exception(ex)[-3:]).replace("\n", "\n\t") + "\n")
                print(f"[{i}/{len(todo)}] {case.case_id} FAILED: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
                torch.cuda.empty_cache()
                continue
            finally:
                res.pop("x", None), res.pop("vol", None)

            rows["ct_fm"][case.case_id] = dict(emb=e1, label=case.label, cid=case.case_id, group=case.group,
                                               shape=ctfm_shape)
            rows["tap_ct"][case.case_id] = dict(emb=e2, label=case.label, cid=case.case_id, group=case.group,
                                                shape=list(tap_shape))
            new += 1
            pk = torch.cuda.max_memory_allocated() / 2**30
            peak_vram = max(peak_vram, pk)
            gpu_times.append(t2 - t0)
            wall = (time.perf_counter() - t_start) / i
            print(f"[{i}/{len(todo)}] {case.case_id} y={case.label} ctfm_in={tuple(ctfm_shape)} tap_in={tap_shape} "
                  f"|e|=({np.linalg.norm(e1):.1f},{np.linalg.norm(e2):.1f}) nas={res['t_nas']:.1f}s "
                  f"cpu={res['t_cpu']:.1f}s gpu=({t1-t0:.2f}+{t2-t1:.2f})s peakVRAM={pk:.1f}GiB "
                  f"wall={wall:.1f}s/scan ETA={wall * (len(todo) - i) / 3600:.2f}h", flush=True)
            if new % args.save_every == 0:
                save_all()
                print(f"[checkpoint] {len(rows['ct_fm'])} -> {npz['ct_fm'].parent}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)  # running loads delete their own temp dirs
        loader.close()
        save_all()
        elapsed = time.perf_counter() - t_start
        left = glob.glob(str(TMP_ROOT / f"model_bench_{ad.name}_*"))
        print(f"[done] {len(rows['ct_fm'])} scans in checkpoints ({new} new, failed={n_failed}); "
              f"throughput={elapsed / max(new, 1):.2f}s/scan wall, gpu={np.mean(gpu_times) if gpu_times else 0:.2f}"
              f"s/scan; peakVRAM={peak_vram:.2f}GiB; tmp leftovers={len(left)}", flush=True)


if __name__ == "__main__":
    main()
