"""Upload built batch-input files to Doubleword and create batch jobs.

Reads output/ocr_batches/batches.json and submits any chunks with
status 'built' to Doubleword as batch jobs.

Uploads run concurrently, since a single upload does not on its own saturate
the link. How much that helps depends on the server side and is not something
we can assume, so the progress bar reports aggregate MB/s: compare it across
runs to see whether raising --concurrency actually moves throughput.

Usage:
    uv run scripts/pipeline/submit_batch.py [--output-root PATH] [--concurrency N]

Options:
    --output-root PATH   Directory containing batches.json (default: output/ocr_batches)
    --concurrency N      Uploads in flight at once (default: 4)

Requires:
    DOUBLEWORD_API_KEY set in the .env file.

Safe to re-run: only chunks still marked 'built' are submitted, so an
interrupted run resumes without duplicating batches. Never run two copies
against the same batches.json -- both would claim the same 'built' chunks and
submit them twice.
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["openai", "python-dotenv", "tqdm"]
# ///

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

BASE_URL = "https://api.doubleword.ai/v1"


def submit_one(client: OpenAI, project_root: Path, chunk: dict) -> dict:
    """Upload one chunk and create its batch job.

    Returns the fields to record against the chunk. Raises on failure, which
    leaves the chunk 'built' so a re-run retries it.
    """
    chunk_path = project_root / chunk["chunk_file"]
    with open(chunk_path, "rb") as fh:
        uploaded = client.files.create(file=fh, purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": chunk["chunk_file"]},
    )
    return {
        "input_file_id": uploaded.id,
        "batch_id": batch.id,
        "output_file_id": batch.output_file_id,
        "error_file_id": batch.error_file_id,
        "status": "submitted",
    }


def main():
    """Read batches.json and submit any 'built' chunks to Doubleword."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="output/ocr_batches")
    parser.add_argument(
        "--concurrency", type=int, default=4, help="Uploads in flight at once (default: 4)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    load_dotenv(project_root / ".env")
    api_key = os.environ.get("DOUBLEWORD_API_KEY")
    if not api_key:
        print("Error: DOUBLEWORD_API_KEY not set (check .env)", file=sys.stderr)
        sys.exit(1)

    batches_json_path = project_root / args.output_root / "batches.json"
    chunks = json.loads(batches_json_path.read_text())

    # Accepting a file of linked images takes Doubleword ~0.33 s per request, so a
    # large chunk can outlast the client's default 10-minute timeout.
    client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=1800)

    to_submit = [c for c in chunks if c["status"] == "built"]
    if not to_submit:
        print("No chunks with status 'built' to submit.")
        return

    total_mb = sum(
        (project_root / c["chunk_file"]).stat().st_size for c in to_submit
    ) / 1e6
    print(
        f"Submitting {len(to_submit)} chunk(s) / {total_mb / 1000:.1f} GB "
        f"at concurrency {args.concurrency}."
    )

    started = time.monotonic()
    sent_mb = 0.0
    n_ok = n_err = 0

    # Uploads run on worker threads; batches.json is written only from this
    # thread as each future lands, so the file needs no locking and an
    # interrupt still leaves an accurate record. A chunk whose upload raised
    # keeps status 'built' and is retried on the next run.
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(submit_one, client, project_root, chunk): chunk for chunk in to_submit
        }
        with tqdm(total=len(futures), desc="Uploading batches", unit="chunk") as bar:
            for future in as_completed(futures):
                chunk = futures[future]
                try:
                    chunk.update(future.result())
                    n_ok += 1
                    tqdm.write(
                        f"  {chunk['chunk_file']} ({chunk['n_requests']} requests)"
                        f" -> batch_id={chunk['batch_id']}"
                    )
                except Exception as exc:  # noqa: BLE001 -- leave 'built' and keep going
                    n_err += 1
                    tqdm.write(f"  FAILED {chunk['chunk_file']}: {exc!r}")

                batches_json_path.write_text(json.dumps(chunks, indent=2))

                sent_mb += (project_root / chunk["chunk_file"]).stat().st_size / 1e6
                elapsed = time.monotonic() - started
                bar.set_postfix_str(
                    f"{sent_mb / 1000:.1f}/{total_mb / 1000:.1f} GB, "
                    f"{sent_mb / elapsed:.2f} MB/s, {n_err} failed"
                )
                bar.update(1)

    batches_json_path.write_text(json.dumps(chunks, indent=2))
    print(f"Done: {n_ok} submitted, {n_err} failed (still 'built' -- re-run to retry).")


if __name__ == "__main__":
    main()
