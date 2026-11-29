#!/usr/bin/env python
"""Download MosMedData (COVID19_1110) from the archive.org mirror into
/workspace/mosmed_full_data/mosmed_data_unzipped/{studies/CT-*,masks}/, matching
DEFAULT_DATA in src/extract_ct_fm.py. Resumable: skips files whose md5 already matches
archive.org metadata. Verifies every downloaded file by md5.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

META_URL = "https://archive.org/metadata/COVID19_1110"
BASE = "https://archive.org/download/COVID19_1110/"
DEST_ROOT = Path("/workspace/mosmed_full_data/mosmed_data_unzipped")
CONCURRENCY = 12


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dest_for(name: str) -> Path:
    # name like "COVID19_1110/studies/CT-1/study_0553.nii.gz" or "COVID19_1110/masks/study_0255_mask.nii.gz"
    rel = name.split("COVID19_1110/", 1)[1]
    return DEST_ROOT / rel


def fetch_one(entry: dict) -> tuple[str, bool, str]:
    name, expected_md5, size = entry["name"], entry["md5"], int(entry["size"])
    dst = dest_for(name)
    if dst.exists() and dst.stat().st_size == size and md5sum(dst) == expected_md5:
        return name, True, "already-ok"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = BASE + urllib.parse.quote(name)
    for attempt in range(1, 4):
        try:
            urllib.request.urlretrieve(url, tmp)
            got = md5sum(tmp)
            if got != expected_md5:
                raise ValueError(f"md5 mismatch: got {got} expected {expected_md5}")
            tmp.replace(dst)
            return name, True, f"ok (attempt {attempt})"
        except Exception as ex:  # retry a few times, archive.org occasionally drops connections
            last = f"{type(ex).__name__}: {ex}"
            time.sleep(2 * attempt)
    tmp.unlink(missing_ok=True)
    return name, False, last


def main() -> None:
    print("[meta] fetching file list...", flush=True)
    with urllib.request.urlopen(META_URL, timeout=60) as r:
        meta = json.load(r)
    files = [f for f in meta["files"] if f["name"].endswith(".nii.gz")]
    print(f"[meta] {len(files)} files to sync -> {DEST_ROOT}", flush=True)

    done, failed = 0, []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
        futs = {ex.submit(fetch_one, f): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            name, ok, msg = fut.result()
            if ok:
                done += 1
            else:
                failed.append(name)
            if i % 20 == 0 or not ok:
                elapsed = time.time() - t0
                eta = elapsed / i * (len(files) - i)
                print(f"[{i}/{len(files)}] {name} {msg} done={done} failed={len(failed)} "
                      f"elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m", flush=True)

    print(f"[done] {done}/{len(files)} ok, {len(failed)} failed", flush=True)
    if failed:
        print("[failed]", failed, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
