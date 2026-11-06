"""Poll the logprobs probe batch to completion, then inspect the response.

Waits for output/ocr_batches/legacy_column_crops/logprobs_probe/batch.json's batch to reach a
terminal state, downloads the output, and reports whether per-token logprobs
came back -- plus per-request aggregates (mean/min logprob, perplexity) so we
can see if they'd separate good from bad OCR before committing the full run.

Usage:
    uv run scripts/experiments/dpi/probe_logprobs.py
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["openai", "python-dotenv"]
# ///

import json
import math
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

BASE_URL = "https://api.doubleword.ai/v1"
PROBE_DIR = Path(__file__).parent.parent.parent.parent / "output" / "ocr_batches" / "legacy_column_crops" / "logprobs_probe"


def main():
    load_dotenv(Path(__file__).parent.parent.parent.parent / ".env")
    client = OpenAI(api_key=os.environ["DOUBLEWORD_API_KEY"], base_url=BASE_URL)
    bid = json.loads((PROBE_DIR / "batch.json").read_text())["batch_id"]

    while True:
        b = client.batches.retrieve(bid)
        rc = b.request_counts
        print(f"status={b.status} {rc.completed if rc else '?'}/{rc.total if rc else '?'}", flush=True)
        if b.status in ("completed", "failed", "cancelled", "expired"):
            break
        time.sleep(60)

    if b.status != "completed" or not b.output_file_id:
        print(f"Batch did not complete cleanly: status={b.status}")
        if b.error_file_id:
            print(client.files.content(b.error_file_id).text[:2000])
        return

    content = client.files.content(b.output_file_id).text
    (PROBE_DIR / "probe_output.jsonl").write_text(content)

    print("\n=== logprobs inspection ===")
    any_logprobs = False
    summary = []
    for line in content.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        body = d.get("response", {}).get("body", {})
        ch = (body.get("choices") or [{}])[0]
        lp = ch.get("logprobs")
        toks = (lp or {}).get("content") or []
        if toks:
            any_logprobs = True
            vals = [t["logprob"] for t in toks]
            mean_lp = sum(vals) / len(vals)
            min_lp = min(vals)
            ppl = math.exp(-mean_lp)
            summary.append((d["custom_id"], len(vals), mean_lp, min_lp, ppl))
        else:
            summary.append((d["custom_id"], 0, None, None, None))

    print(f"per-token logprobs returned: {any_logprobs}\n")
    print(f"{'custom_id':40s} {'ntok':>5} {'mean_lp':>9} {'min_lp':>9} {'ppl':>8}")
    for cid, n, mlp, mnlp, ppl in summary:
        if mlp is None:
            print(f"{cid:40s} {n:>5}   (no logprobs)")
        else:
            print(f"{cid:40s} {n:>5} {mlp:>9.3f} {mnlp:>9.3f} {ppl:>8.2f}")

    json.dump(
        [{"custom_id": c, "n_tokens": n, "mean_logprob": m, "min_logprob": mn, "perplexity": p}
         for c, n, m, mn, p in summary],
        open(PROBE_DIR / "probe_logprob_summary.json", "w"),
        indent=2,
    )
    print(f"\nSaved raw output + summary to {PROBE_DIR}")


if __name__ == "__main__":
    main()
