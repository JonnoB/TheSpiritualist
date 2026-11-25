"""Run Datalab's hosted API over the full GT pages. Score with score_hosted.py.

Full pages, not crops: each request is the original 300 DPI page scan
(data/spiritualist_images_original/<page>.jpg), so Datalab does its own layout
and reading order. Two endpoints:

    convert   /convert, markdown output. Page headers and footers are kept
              (Datalab drops them by default and the GT transcribes them).
    extract   /extract with a one-field schema asking for every text block on
              the page, verbatim, in reading order. This is the LLM extraction
              path, so it can paraphrase, skip or truncate; that is what is
              being tested.

The mode (fast, balanced, accurate) is set explicitly for both, since the SDK
and the REST API have different defaults. Each page's full response is saved
to output/datalab/<endpoint>_<mode>/raw/<page>.json, so rescoring never pays
twice; pages already saved are skipped.

Score with score_hosted.py, which reads these and the LlamaParse runs.

Usage:
    uv run scripts/experiments/models/run_datalab.py run --endpoint convert --mode fast
    uv run scripts/experiments/models/run_datalab.py run --endpoint extract --mode fast
    Options for run: --pages 0001_p001 ... (subset), --workers N (default 4)
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

IMAGES = PROJECT_ROOT / "data" / "spiritualist_images_original"
GT_TEXT = PROJECT_ROOT / "data" / "ordered_text" / "gt"
OUT_ROOT = PROJECT_ROOT / "output" / "datalab"

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "text_blocks": {
            "type": "array",
            "description": (
                "Every block of text on this newspaper page, in reading order, "
                "transcribed verbatim and in full: running headers, mastheads, "
                "headlines, article text, letters, advertisements and footers. "
                "Do not summarise, correct, translate or omit anything."
            ),
            "items": {"type": "string"},
        }
    },
    "required": ["text_blocks"],
}


def pages() -> list[str]:
    return sorted(p.stem for p in GT_TEXT.glob("*.txt"))


def run_page(api_key: str, endpoint: str, mode: str, page: str) -> dict:
    from datalab_sdk import ConvertOptions, DatalabClient, ExtractOptions

    # One client per call: the sync client wraps an event loop and cannot be
    # shared between threads.
    client = DatalabClient(api_key=api_key)

    image = IMAGES / f"{page}.jpg"
    if endpoint == "convert":
        opts = ConvertOptions(
            mode=mode,
            output_format="markdown",
            disable_image_extraction=True,
            keep_pageheader_in_output=True,
            keep_pagefooter_in_output=True,
        )
        res = client.convert(image, options=opts)
    else:
        opts = ExtractOptions(
            page_schema=json.dumps(EXTRACT_SCHEMA),
            mode=mode,
            extraction_mode=mode,
        )
        res = client.extract(image, options=opts)
    return {
        "page": page,
        "endpoint": endpoint,
        "mode": mode,
        "success": res.success,
        "error": res.error,
        "markdown": res.markdown,
        "extraction_schema_json": res.extraction_schema_json,
        "parse_quality_score": res.parse_quality_score,
        "extraction_score_average": res.extraction_score_average,
        "runtime": res.runtime,
        "cost_breakdown": res.cost_breakdown,
        "versions": res.versions,
        "request_id": res.request_id,
    }


def cmd_run(args) -> None:
    import os

    load_dotenv(PROJECT_ROOT / ".env")
    raw = OUT_ROOT / f"{args.endpoint}_{args.mode}" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    todo = [p for p in (args.pages or pages()) if not (raw / f"{p}.json").exists()]
    print(f"{args.endpoint} {args.mode}: {len(todo)} pages to run -> {raw}")
    api_key = os.environ.get("DATALAB_API_KEY")  # passed explicitly: the SDK reads env at import
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(run_page, api_key, args.endpoint, args.mode, p): p for p in todo}
        for fut in as_completed(futs):
            page = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # 402 credits_exhausted lands here: stop, don't retry
                print(f"  {page}: FAILED {type(exc).__name__}: {exc}")
                if "402" in str(exc) or "credits" in str(exc).lower():
                    pool.shutdown(cancel_futures=True)
                    raise SystemExit("Out of Datalab credit; stopping.")
                continue
            (raw / f"{page}.json").write_text(json.dumps(rec, indent=1, default=str))
            print(f"  {page}: ok={rec['success']} runtime={rec['runtime']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--endpoint", choices=["convert", "extract"], required=True)
    r.add_argument("--mode", choices=["fast", "balanced", "accurate"], default="fast")
    r.add_argument("--pages", nargs="+")
    r.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
