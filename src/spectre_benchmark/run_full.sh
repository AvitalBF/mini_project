#!/usr/bin/env bash
# Full sequential SPECTRE benchmark run. Each dataset continues from its checkpoint (--resume);
# a failure in one dataset is logged and the loop moves on to the next.
# Per-dataset log: /workspace/outputs/spectre_benchmark/<ds>/full.log ; master log = this script's stdout.
cd /workspace/src || exit 1
for d in PI-CAI PANORAMA RSNA_CSF RSNA_PED; do
  echo "=== $(date '+%F %T') START $d"
  python -u -m spectre_benchmark.run --dataset "$d" --resume </dev/null 2>&1 \
    | tee -a "/workspace/outputs/spectre_benchmark/$d/full.log"
  echo "=== $(date '+%F %T') END $d exit=${PIPESTATUS[0]}"
done
echo "=== $(date '+%F %T') ALL DONE"
