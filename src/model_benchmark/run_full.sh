#!/usr/bin/env bash
# Full sequential CT-FM + TAP-CT benchmark: PI-CAI -> RSNA_CSF -> PANORAMA (RSNA_PED skipped).
# Each dataset resumes from its checkpoint; a failing dataset logs its exit code and the loop continues.
# Per-dataset log: /workspace/outputs/model_benchmark/<ds>/full.log ; master log = this script's stdout.
cd /workspace/src || exit 1
for d in PI-CAI RSNA_CSF PANORAMA; do
  mkdir -p "/workspace/outputs/model_benchmark/$d"
  echo "=== $(date '+%F %T') START $d"
  python -u -m model_benchmark.run --dataset "$d" --resume --workers 3 --inflight 4 </dev/null 2>&1 \
    | tee -a "/workspace/outputs/model_benchmark/$d/full.log"
  echo "=== $(date '+%F %T') END $d exit=${PIPESTATUS[0]}"
done
python -u -m model_benchmark.summarize </dev/null 2>&1
echo "=== $(date '+%F %T') ALL DONE (summary exit=$?)"
