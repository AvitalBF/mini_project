"""Overnight TotalSegmentator run (--ml --fast, 3 mm, one multi-label .nii.gz per scan).

  1. MosMedData  /workspace/mosmed_full_data/.../studies/CT-*/*.nii.gz  (1,110)  -> totalseg_outputs/MosMedData/
  2. PANORAMA    /mnt/nas/CT_project_datasets/PANORAMA/batch_*.zip     (2,238)  -> totalseg_outputs/PANORAMA/

Resumable: a scan is skipped if its final .nii.gz exists. Each mask is written to a *.partial.nii.gz
name and renamed only when complete, so a crash never leaves a "finished-looking" truncated file.
NAS is read-only: PANORAMA members are streamed out of the zips by one prefetch thread into a per-scan
temp dir under /tmp, which is deleted right after that scan is segmented (or fails).
One failing scan is logged and skipped; the run never stops for it.

Launch:
  nohup python -u /workspace/scripts/run_totalseg_fast_overnight.py > /workspace/totalseg_outputs/overnight.log 2>&1 &
"""
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spectre_benchmark.datasets import Panorama  # noqa: E402  (zip index + read-only member streaming)
from totalsegmentator.python_api import totalsegmentator  # noqa: E402

MOSMED = Path("/workspace/mosmed_full_data/mosmed_data_unzipped/studies")
OUT = Path("/workspace/totalseg_outputs")
TMP_PREFIX = "totalseg_overnight_"
PREFETCH = 2  # scans unpacked ahead of the GPU


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def segment(src: Path, out: Path) -> None:
    part = out.with_name(out.name.replace(".nii.gz", ".partial.nii.gz"))
    part.unlink(missing_ok=True)
    totalsegmentator(str(src), str(part), ml=True, fast=True, quiet=True, device="gpu")
    if not part.exists() or part.stat().st_size == 0:
        raise RuntimeError("TotalSegmentator produced no output")
    part.rename(out)


class Stats:
    def __init__(self, name: str, total: int):
        self.name, self.total = name, total
        self.done = self.skipped = self.failed = 0
        self.t0 = time.time()

    def line(self, i: int, case: str, status: str, secs: float) -> str:
        n = self.done + self.failed
        el = time.time() - self.t0
        remaining = self.total - i
        eta = (el / n * remaining / 3600) if n else float("nan")
        return (f"{self.name} [{i}/{self.total}] {case} {status} {secs:.1f}s | ok={self.done} "
                f"skip={self.skipped} fail={self.failed} | ETA {eta:.1f} h")

    def summary(self) -> str:
        return (f"{self.name} FINISHED: ok={self.done} skipped={self.skipped} failed={self.failed} "
                f"in {(time.time() - self.t0) / 3600:.2f} h")


def run_mosmed() -> None:
    files = sorted(MOSMED.glob("CT-*/*.nii.gz"))
    od = OUT / "MosMedData"
    od.mkdir(parents=True, exist_ok=True)
    st = Stats("MosMedData", len(files))
    log(f"MosMedData: {len(files)} scans")
    for i, f in enumerate(files, 1):
        out = od / f.name  # study_XXXX.nii.gz, unique across CT-* folders
        if out.exists():
            st.skipped += 1
            continue
        t = time.time()
        try:
            segment(f, out)
            st.done += 1
            log(st.line(i, f.stem.split(".")[0], "OK", time.time() - t))
        except Exception as e:
            st.failed += 1
            log(st.line(i, f.stem.split(".")[0], f"FAIL {e!r}", time.time() - t))
            traceback.print_exc()
    log(st.summary())


def run_panorama() -> None:
    log("PANORAMA: indexing zips (read-only) ...")
    ad = Panorama()
    cases = sorted(ad.cases(), key=lambda c: c.case_id)
    od = OUT / "PANORAMA"
    od.mkdir(parents=True, exist_ok=True)
    st = Stats("PANORAMA", len(cases))
    todo = [(i, c) for i, c in enumerate(cases, 1) if not (od / f"{c.case_id}.nii.gz").exists()]
    st.skipped = len(cases) - len(todo)
    log(f"PANORAMA: {len(cases)} scans, {st.skipped} already done, {len(todo)} to run")

    q: queue.Queue = queue.Queue(maxsize=PREFETCH)
    stop = threading.Event()

    def producer() -> None:  # sole user of the zip handles
        try:
            for i, c in todo:
                if stop.is_set():
                    break
                tmp = Path(tempfile.mkdtemp(prefix=TMP_PREFIX))
                t = time.time()
                try:
                    src = ad.materialize(c, tmp)
                    item = (i, c, tmp, src, None, time.time() - t)
                except Exception as e:
                    item = (i, c, tmp, None, e, time.time() - t)
                while not stop.is_set():
                    try:
                        q.put(item, timeout=5)
                        break
                    except queue.Full:
                        pass
                else:
                    shutil.rmtree(tmp, ignore_errors=True)
        finally:
            q.put(None)
            ad.close()

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    try:
        while (item := q.get()) is not None:
            i, c, tmp, src, err, io_s = item
            t = time.time()
            try:
                if err is not None:
                    raise err
                segment(src, od / f"{c.case_id}.nii.gz")
                st.done += 1
                log(st.line(i, c.case_id, f"OK (unzip {io_s:.1f}s)", time.time() - t))
            except Exception as e:
                st.failed += 1
                log(st.line(i, c.case_id, f"FAIL {e!r}", time.time() - t))
                traceback.print_exc()
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    finally:
        stop.set()
        while True:  # drain + delete anything already unpacked
            try:
                item = q.get_nowait()
            except queue.Empty:
                if not th.is_alive():
                    break
                time.sleep(0.5)
                continue
            if item is None:
                break
            shutil.rmtree(item[2], ignore_errors=True)
    log(st.summary())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for d in Path(tempfile.gettempdir()).glob(TMP_PREFIX + "*"):  # leftovers from a killed run
        shutil.rmtree(d, ignore_errors=True)
    for p in OUT.glob("*/*.partial.nii.gz"):
        p.unlink()
    log("=== TotalSegmentator --ml --fast overnight run started (RSNA_CSF intentionally not included) ===")
    for step in (run_mosmed, run_panorama):
        try:
            step()
        except Exception:
            log(f"{step.__name__} aborted with an unexpected error; continuing with next dataset")
            traceback.print_exc()
    log("=== ALL DONE ===")


if __name__ == "__main__":
    main()
