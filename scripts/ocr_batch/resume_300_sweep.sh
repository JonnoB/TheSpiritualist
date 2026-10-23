#!/usr/bin/env bash
# RESUME the 300-DPI temperature sweep after an interruption.
#
# Safe to re-run as many times as needed:
#   - submit step only picks up chunks still marked "built" (already-submitted
#     chunks are skipped), so no duplicate batches.
#   - build step is skipped entirely for any temp already built, because
#     build_batch.py refuses to clobber a batches.json that has
#     submitted entries. That refusal is why we must NOT blindly re-run build.
set -uo pipefail
cd /home/jbantu/TheSpiritualist

MANIFEST=data/selfconsistency_300/manifest.csv
CROPS=data/data_crops_gt_dpi

# Submit any chunks still "built" in an existing output-root.
submit_only () {
  local root="$1"
  [ -f "$root/batches.json" ] || return 0
  local pending
  pending=$(python3 -c "import json;print(sum(1 for c in json.load(open('$root/batches.json')) if c['status']=='built'))")
  if [ "$pending" -eq 0 ]; then
    echo "=== [$(date -Is)] $root: nothing pending, skipping ==="
    return 0
  fi
  echo "=== [$(date -Is)] SUBMIT (resume) $root: $pending chunk(s) pending ==="
  uv run scripts/pipeline/submit_batch.py --output-root "$root" 2>/dev/null
}

# Build (only if never built) then submit.
build_and_submit () {
  local temp="$1" root="$2"
  if [ -f "$root/batches.json" ]; then
    submit_only "$root"
    return 0
  fi
  echo "=== [$(date -Is)] BUILD temp=$temp -> $root ==="
  uv run scripts/pipeline/build_batch.py --no-resize \
    --manifest "$MANIFEST" --crops-dir "$CROPS" \
    --temperature "$temp" --output-root "$root" 2>/dev/null \
    || { echo "!!! BUILD FAILED temp=$temp"; return 1; }
  echo "=== [$(date -Is)] SUBMIT temp=$temp -> $root ==="
  uv run scripts/pipeline/submit_batch.py --output-root "$root" 2>/dev/null
  df -h /home/jbantu | tail -1
}

submit_only       output/ocr_batches/selfconsistency_300_t0
submit_only       output/ocr_batches/selfconsistency_300_t0.1
build_and_submit 0.5 output/ocr_batches/selfconsistency_300_t0.5
build_and_submit 1.0 output/ocr_batches/selfconsistency_300
build_and_submit 2.0 output/ocr_batches/selfconsistency_300_t2.0

echo "=== [$(date -Is)] RESUME PASS COMPLETE ==="
