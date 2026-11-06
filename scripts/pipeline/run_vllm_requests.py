"""Send batch request files to a vLLM server and save the responses.

This replaces Doubleword's batch service when olmOCR runs on a rented GPU. It
reads the files build_batch.py writes (<root>/input/batch_NNNN.jsonl) and sends
each request as it stands, so the prompt and settings are the ones build_batch.py
chose. Responses go to <root>/raw/batch_NNNN_output.jsonl in Doubleword's format,
so build_results.py reads them unchanged. Requests that fail go to
batch_NNNN_error.jsonl.

Every response is saved as it arrives. Running the same command again skips
requests that already succeeded and retries the rest, so it is always safe to
stop and restart. After 50 failures in a row the run stops, rather than paying
for a machine that is only collecting errors.

Usage:
    python run_vllm_requests.py output/runpod_gt_t0
    python run_vllm_requests.py --limit 2000 output/ocr_frames_t0 output/ocr_frames_t1_k5
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["httpx"]
# ///

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

MAX_ATTEMPTS = 5
MAX_FAILURES_IN_A_ROW = 50
REQUEST_TIMEOUT_S = 900
PROGRESS_EVERY_S = 30


def finished_ids(path: Path) -> set:
    """Return the custom_ids saved in an output file.

    A crash can leave a half-written last line, which would break build_results.py,
    so it is removed here and that request is sent again.
    """
    if not path.exists():
        return set()
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end < len(data):
        with path.open("r+b") as fh:
            fh.truncate(end)
    return {json.loads(line)["custom_id"] for line in data[:end].splitlines() if line.strip()}


def pending_requests(root: Path, limit=None) -> list:
    """Return (chunk name, request) for every request without a saved response."""
    files = sorted((root / "input").glob("*.jsonl"))
    if not files:
        sys.exit(f"Error: no request files under {root / 'input'}")
    pending = []
    for path in files:
        done = finished_ids(root / "raw" / f"{path.stem}_output.jsonl")
        with path.open() as fh:
            for line in fh:
                if line.strip():
                    request = json.loads(line)
                    if request["custom_id"] not in done:
                        pending.append((path.stem, request))
                        if limit and len(pending) >= limit:
                            return pending
    return pending


async def send(client: httpx.AsyncClient, base_url: str, request: dict) -> dict:
    """Send one request, retrying with a growing wait. Returns the record to save."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            reply = await client.post(f"{base_url}/chat/completions", json=request["body"])
            if reply.status_code == 200:
                return {"custom_id": request["custom_id"],
                        "response": {"status_code": 200, "body": reply.json()}}
            problem = f"HTTP {reply.status_code}: {reply.text[:500]}"
        except (httpx.HTTPError, ValueError) as exc:
            problem = repr(exc)
        if attempt < MAX_ATTEMPTS - 1:
            await asyncio.sleep(2**attempt)
    return {"custom_id": request["custom_id"], "error": problem}


async def run_root(root: Path, base_url: str, concurrency: int, limit=None) -> bool:
    """Work through one batch root. Returns False if the run gave up early."""
    pending = pending_requests(root, limit)
    print(f"{root}: {len(pending)} request(s) to send", flush=True)
    (root / "raw").mkdir(exist_ok=True)
    queue = iter(pending)
    files: dict = {}
    sent = saved = failed = in_a_row = tokens = 0
    start = last_report = time.monotonic()

    def report():
        elapsed = time.monotonic() - start
        rate = sent / elapsed if elapsed else 0
        hours_left = (len(pending) - sent) / rate / 3600 if rate else float("inf")
        print(f"{sent}/{len(pending)} sent, {failed} failed | {rate:.1f} requests/s, "
              f"{tokens / elapsed if elapsed else 0:.0f} tokens/s | {hours_left:.1f} h left", flush=True)

    def save(chunk: str, record: dict):
        kind = "error" if "error" in record else "output"
        name = f"{chunk}_{kind}.jsonl"
        if name not in files:
            files[name] = (root / "raw" / name).open("a")
        files[name].write(json.dumps(record) + "\n")
        files[name].flush()

    async def worker(client: httpx.AsyncClient):
        nonlocal sent, saved, failed, in_a_row, tokens, last_report
        for chunk, request in queue:
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                return
            record = await send(client, base_url, request)
            save(chunk, record)
            sent += 1
            if "error" in record:
                failed += 1
                in_a_row += 1
                print(f"failed {record['custom_id']}: {record['error'][:200]}", flush=True)
            else:
                saved += 1
                in_a_row = 0
                tokens += record["response"]["body"].get("usage", {}).get("completion_tokens", 0)
            if time.monotonic() - last_report >= PROGRESS_EVERY_S:
                last_report = time.monotonic()
                report()

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S, limits=limits) as client:
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
    for fh in files.values():
        fh.close()

    report()
    print(f"{root}: {saved} saved, {failed} failed", flush=True)
    if in_a_row >= MAX_FAILURES_IN_A_ROW:
        print(f"Stopped after {in_a_row} failures in a row. Fix the cause, then run this again.", flush=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="Batch roots, each holding an input/ folder")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--concurrency", type=int, default=64, help="Requests in flight at once")
    parser.add_argument("--limit", type=int, help="Send at most this many new requests per root (timing test)")
    args = parser.parse_args()

    for root in args.roots:
        if not asyncio.run(run_root(root, args.base_url, args.concurrency, args.limit)):
            sys.exit(1)


if __name__ == "__main__":
    main()
