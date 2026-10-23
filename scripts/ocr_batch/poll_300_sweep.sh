#!/usr/bin/env bash
# Poll + download all 300-DPI sweep temps. Safe to re-run; only newly-completed
# batches are downloaded.
set -uo pipefail
cd /home/jbantu/TheSpiritualist
for root in selfconsistency_300_t0 selfconsistency_300_t0.1 \
            selfconsistency_300_t0.5 selfconsistency_300 selfconsistency_300_t2.0; do
  echo "=== [$(date -Is)] POLL $root ==="
  uv run scripts/pipeline/download_results.py \
    --output-root "output/ocr_batches/$root" 2>/dev/null
done
echo "=== [$(date -Is)] POLL PASS COMPLETE ==="
