"""Run LlamaParse (LlamaCloud) over the full GT pages, mirroring run_datalab.py.

Full pages, not crops: each request is the original 300 DPI page scan
(data/spiritualist_images_original/<page>.jpg). Two endpoints:

    parse     /parse, markdown output, at --tier (fast, cost_effective,
              agentic, agentic_plus).
    extract   /extract with the same one-field schema as the Datalab run
              (every text block on the page, verbatim, in reading order).
              --tier is the parse tier; the extract tier is --extract-tier,
              default cost_effective, the cheapest tier that parses first
              (turbo skips parsing and costs more).

Each page's response is saved to output/llamaparse/<endpoint>_<tier>/raw/<page>.json;
pages already saved are skipped. Score with score_hosted.py.

Usage:
    uv run scripts/experiments/models/run_llamaparse.py --endpoint parse --tier fast
    uv run scripts/experiments/models/run_llamaparse.py --endpoint extract --tier fast
    Options: --pages 0001_p001 ... (subset), --workers N (default 4),
             --extract-tier T (extract only)
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from run_datalab import EXTRACT_SCHEMA, IMAGES, PROJECT_ROOT, pages

OUT_ROOT = PROJECT_ROOT / "output" / "llamaparse"
TIERS = ["fast", "cost_effective", "agentic", "agentic_plus"]


def run_page(client, endpoint: str, tier: str, extract_tier: str, page: str) -> dict:
    image = IMAGES / f"{page}.jpg"
    rec = {"page": page, "endpoint": endpoint, "tier": tier}
    if endpoint == "parse":
        with open(image, "rb") as fh:
            res = client.parsing.parse(
                tier=tier,
                version="latest",
                upload_file=(image.name, fh, "image/jpeg"),
                expand=["markdown", "text"],
                timeout=900,
            )
        rec |= {
            "job_id": res.job.id,
            "status": str(res.job.status),
            "markdown": res.markdown_full
            or "\n\n".join(getattr(p, "markdown", "") for p in (res.markdown.pages if res.markdown else [])),
            "text": "\n\n".join(p.text for p in res.text.pages) if res.text else None,
            "job": res.job.model_dump(mode="json"),
        }
        return rec

    file_obj = client.files.create(file=image, purpose="extract")
    job = client.extract.create(
        file_input=file_obj.id,
        configuration={
            "data_schema": EXTRACT_SCHEMA,
            "parse_tier": tier,
            "tier": extract_tier,
        },
    )
    t0 = time.time()
    while job.status not in ("COMPLETED", "FAILED", "CANCELLED"):
        if time.time() - t0 > 1800:
            raise TimeoutError(f"extract job {job.id} still {job.status} after 30 min")
        time.sleep(3)
        job = client.extract.get(job.id)
    rec |= {
        "extract_tier": extract_tier,
        "job_id": job.id,
        "status": job.status,
        "error": getattr(job, "error_message", None),
        "extract_result": job.extract_result,
        "job": job.model_dump(mode="json"),
    }
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", choices=["parse", "extract"], required=True)
    parser.add_argument("--tier", choices=TIERS, default="fast")
    parser.add_argument("--extract-tier", choices=["cost_effective", "agentic", "agentic_plus", "turbo"], default="cost_effective")
    parser.add_argument("--pages", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    from llama_cloud import LlamaCloud

    load_dotenv(PROJECT_ROOT / ".env")
    client = LlamaCloud(api_key=os.environ["LLAMAPARSE_API_KEY"])  # httpx client: thread-safe
    name = f"{args.endpoint}_{args.tier}"
    if args.endpoint == "extract" and args.extract_tier != "cost_effective":
        name += f"_x{args.extract_tier}"
    raw = OUT_ROOT / name / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    todo = [p for p in (args.pages or pages()) if not (raw / f"{p}.json").exists()]
    print(f"{name}: {len(todo)} pages to run -> {raw}", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(run_page, client, args.endpoint, args.tier, args.extract_tier, p): p for p in todo}
        for fut in as_completed(futs):
            page = futs[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                print(f"  {page}: FAILED {type(exc).__name__}: {exc}", flush=True)
                if "402" in str(exc) or "credit" in str(exc).lower():
                    pool.shutdown(cancel_futures=True)
                    raise SystemExit("Out of LlamaCloud credit; stopping.")
                continue
            (raw / f"{page}.json").write_text(json.dumps(rec, indent=1, default=str))
            print(f"  {page}: {rec['status']}", flush=True)


if __name__ == "__main__":
    main()
