#!/usr/bin/env bash
# Overnight CT-FM + TAP-CT benchmark on RSNA_PED (7,122 studies; 157 indeterminate excluded), LogReg-only report.
#
#   nohup bash /workspace/src/model_benchmark/run_rsna_ped_overnight.sh \
#       > /workspace/outputs/model_benchmark/rsna_ped_overnight.log 2>&1 < /dev/null &
#
# Extraction: CT-FM and TAP-CT are embedded in ONE pass over the NAS (model_benchmark.run reads each study
# from the 900 GB zip once and feeds both models; "both-or-neither" checkpoints). Running the two models as
# separate passes would read every study from the NAS twice (~2x wall time) and produce identical embeddings.
# Already-complete checkpoints are skipped via --resume; a crash is retried (resume) up to 3 times.
# Then: verify -> LogReg eval for CT-FM and TAP-CT -> comparison.{md,json} vs SPECTRE -> fold-identity check.
# No git operations; the NAS is only read.
set -u
cd /workspace/src || exit 1
DS=RSNA_PED
OUT=/workspace/outputs/model_benchmark/$DS
RES=/workspace/results/model_benchmark/$DS
EXPECTED=7122
mkdir -p "$OUT"

n_done() {  # number of studies present in BOTH checkpoints
  python - <<EOF 2>/dev/null || echo 0
import numpy as np
from pathlib import Path
p = [Path("$OUT/ct_fm_embeddings.npz"), Path("$OUT/tap_ct_embeddings.npz")]
print(min(len(np.load(x)["case_ids"]) for x in p) if all(x.exists() for x in p) else 0)
EOF
}

echo "=== $(date '+%F %T') START $DS overnight (host $(hostname), pid $$)"
for attempt in 1 2 3; do
  done_n=$(n_done)
  echo "=== $(date '+%F %T') extraction attempt $attempt: $done_n/$EXPECTED already in checkpoints"
  python -u -m model_benchmark.run --dataset "$DS" --resume --skip-eval --workers 3 --inflight 4 </dev/null 2>&1 \
    | tee -a "$OUT/full.log"
  rc=${PIPESTATUS[0]}
  done_n=$(n_done)
  echo "=== $(date '+%F %T') extraction attempt $attempt exit=$rc; $done_n/$EXPECTED in checkpoints"
  # complete (failed scans are logged in failed_scans.log and not retried by --resume within one run)
  [ "$rc" -eq 0 ] && break
  sleep 60
done

echo "=== $(date '+%F %T') EVAL (LogReg reported; folds = 5-fold StratifiedGroupKFold, seed 42)"
python -u -m model_benchmark.run --dataset "$DS" --eval-only </dev/null 2>&1 | tee -a "$OUT/full.log"
echo "=== $(date '+%F %T') eval exit=${PIPESTATUS[0]}"

echo "=== $(date '+%F %T') CHECK same studies + same order as SPECTRE (=> identical folds)"
python - <<'EOF'
import numpy as np
s = np.load("/workspace/outputs/spectre_benchmark/RSNA_PED/spectre_embeddings.npz")
for m in ("ct_fm", "tap_ct"):
    try:
        d = np.load(f"/workspace/outputs/model_benchmark/RSNA_PED/{m}_embeddings.npz")
    except FileNotFoundError:
        print(f"[check] {m}: no checkpoint"); continue
    same = (len(d["case_ids"]) == len(s["case_ids"]) and (d["case_ids"] == s["case_ids"]).all()
            and (d["labels"] == s["labels"]).all() and (d["groups"] == s["groups"]).all())
    print(f"[check] {m}: n={len(d['case_ids'])} vs SPECTRE n={len(s['case_ids'])}; "
          f"identical ids/labels/groups/order={bool(same)}"
          + ("" if same else f"; missing vs SPECTRE={len(set(s['case_ids']) - set(d['case_ids']))}"))
EOF
[ -f "$RES/comparison.md" ] && cat "$RES/comparison.md"
echo "=== $(date '+%F %T') ALL DONE"
