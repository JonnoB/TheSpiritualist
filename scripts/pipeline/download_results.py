"""Poll submitted Doubleword batches and download results once completed.

Checks the status of every submitted batch job, downloads output/error
JSONL files when jobs finish, and updates batches.json.

Usage:
    uv run scripts/pipeline/download_results.py [--output-root PATH]

Options:
    --output-root PATH   Directory containing batches.json (default: output/ocr_batches)

Requires:
    DOUBLEWORD_API_KEY set in the .env file.

Safe to re-run; only newly-completed batches will be downloaded.
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["openai", "python-dotenv", "requests"]
# ///

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI

BASE_URL = "https://api.doubleword.ai/v1"


def download_file(api_key: str, file_id: str, dest: Path):
    """Download a file from Doubleword by file_id and save it to dest."""
    url = f"{BASE_URL}/files/{file_id}/content"
    resp = requests.get(url, headers={"Authorization": f"Bearer {api_key}"})
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    if resp.headers.get("X-Incomplete") == "true":
        print(f"  warning: {dest.name} downloaded but marked incomplete by server")


def main():
    """Poll batch statuses and download output/error files for completed batches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="output/ocr_batches")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    load_dotenv(project_root / ".env")
    api_key = os.environ.get("DOUBLEWORD_API_KEY")
    if not api_key:
        print("Error: DOUBLEWORD_API_KEY not set (check .env)", file=sys.stderr)
        sys.exit(1)

    output_root = project_root / args.output_root
    batches_json_path = output_root / "batches.json"
    raw_dir = output_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    chunks = json.loads(batches_json_path.read_text())
    client = OpenAI(api_key=api_key, base_url=BASE_URL)

    changed = False
    for chunk in chunks:
        if chunk["status"] == "downloaded" or "batch_id" not in chunk:
            continue

        batch = client.batches.retrieve(chunk["batch_id"])
        print(f"{chunk['batch_id']}: {batch.status} ({batch.request_counts})")

        if batch.status != chunk["status"]:
            chunk["status"] = batch.status
            changed = True

        if batch.status == "completed":
            stem = chunk["batch_id"]
            download_file(api_key, batch.output_file_id, raw_dir / f"{stem}_output.jsonl")
            if batch.request_counts.failed:
                download_file(api_key, batch.error_file_id, raw_dir / f"{stem}_error.jsonl")
            chunk["status"] = "downloaded"
            changed = True
            print(f"  downloaded -> {raw_dir / (stem + '_output.jsonl')}")

    if changed:
        batches_json_path.write_text(json.dumps(chunks, indent=2))

    remaining = [c for c in chunks if c["status"] != "downloaded"]
    if remaining:
        print(f"{len(remaining)} chunk(s) not yet downloaded. Re-run later to keep polling.")
    else:
        print("All chunks downloaded.")


if __name__ == "__main__":
    main()
