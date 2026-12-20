#!/usr/bin/env bash
# Overnight chain: split -> NAS streaming prep (resume-safe) -> E0 2D/2.5D -> E3 2D/2.5D -> E7_ls (winning mode) -> test eval.
# Launch:  cd /workspace/dinov3_panorama && nohup bash run_overnight.sh > overnight.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1

step() {
  echo "=== $(date '+%F %T') START: $*"
  nice -n 10 python -u "$@" 2>&1 | grep --line-buffered -v -i -E "UserWarning|warnings.warn|FutureWarning"
  local rc=${PIPESTATUS[0]}   # exit code of python, not grep
  if [ "$rc" -ne 0 ]; then echo "=== $(date '+%F %T') FAILED (exit $rc): $*"; return "$rc"; fi
  echo "=== $(date '+%F %T') DONE: $*"
}

step scripts/make_split.py || exit 1
# NAS reads can hiccup: prepare is resume-safe, so retry up to 3 times
for attempt in 1 2 3; do
  if step scripts/prepare_panorama.py; then break; fi
  [ "$attempt" -eq 3 ] && { echo "=== prepare failed 3x, stopping"; exit 1; }
  echo "=== retrying prepare (attempt $((attempt + 1)))"; sleep 60
done
step scripts/run_e0.py --mode 2d || exit 1
step scripts/run_e0.py --mode 25d || exit 1
step scripts/train_peft.py --exp E3 --mode 2d || exit 1
step scripts/train_peft.py --exp E3 --mode 25d || exit 1
step scripts/train_peft.py --exp E7_ls --mode auto || exit 1
step scripts/eval_test.py || exit 1
echo "=== $(date '+%F %T') ALL DONE"
