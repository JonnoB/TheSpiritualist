"""Build the benchmark's temperature-1 resend set, routing collapses correctly.

`route.py` splits the router's selection two ways: outputs that hit the token
cap go to a temperature-0 re-run with a raised cap, everything else to a
temperature-1 resample, and the capped ones are dropped from the hot set "even
when the router also selected them". That split reads `finish_reason ==
"length"` as evidence of a dense table that ran out of budget.

On this corpus it isn't. A collapsed decode loops until it hits whatever cap
exists, so capping is near-certain given collapse and uncommon given density --
the capped population is therefore dominated by collapses, and the production
rule infers the conditional backwards. The evidence, on the benchmark and on
production respectively:

* All 10 capped benchmark regions are loops, including all four labelled
  `table`: 41-43px crops emitting 8,191 characters of "-- -- --".
* Across production's 241k regions, capped outputs have median trigram
  repetition 0.999 against 0.000, compress to 0.008 of their size against
  0.891, and carry 62 tokens per 1000px of crop area against 0.42 -- roughly
  150x more text than their pixel area can hold. Their median crop height is
  86px, one to two lines of newsprint. Density would make capped crops large;
  they are unusually small.
* The router already catches them: 1,297 of production's 1,316 capped regions
  score P >= 0.7, and 1,203 score exactly 1.0.

So the crude detector is overriding the accurate one, and re-running a looping
decode with twice the token budget buys twice the loop. This script keeps the
router's selection intact instead: every selected region goes hot.

Tables are dropped rather than resampled. The ground truth never transcribed
them, so the benchmark cannot measure either treatment, and spending requests on
a class that is filtered out of scoring is waste. In production they are the one
case where a raised cap is the right answer -- but that is a claim this
benchmark has no evidence for either way, and it should not be settled here.

Usage:
    uv run scripts/benchmark/build_hot_manifest.py [OPTIONS]

Options:
    --routing PATH    Router scores from route.py (default: data/benchmark_spacer/routing.parquet)
    --manifest PATH   Crop manifest (default: data/benchmark_spacer/pred_regions.parquet)
    --out PATH        Output resend manifest (default: data/benchmark_spacer/hot_manifest.parquet)
    --exclude-labels  Classes to leave out, comma-separated (default: table)

The output keeps the manifest's own schema, so it runs through build_batch.py
unchanged:

    uv run scripts/pipeline/build_batch.py \\
        --manifest data/benchmark_spacer/hot_manifest.parquet \\
        --output-root output/ocr_bench_t1 --no-resize --temperature 1
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow"]
# ///

import argparse
import sys
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--routing", default="data/benchmark_spacer/routing.parquet")
    parser.add_argument("--manifest", default="data/benchmark_spacer/pred_regions.parquet")
    parser.add_argument("--out", default="data/benchmark_spacer/hot_manifest.parquet")
    parser.add_argument("--exclude-labels", default="table")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    excluded = {lbl.strip() for lbl in args.exclude_labels.split(",") if lbl.strip()}

    routing = pd.read_parquet(project_root / args.routing)
    manifest = pd.read_parquet(project_root / args.manifest)

    if "selected" not in routing.columns:
        print(
            "Error: routing.parquet has no `selected` column -- route.py was run "
            "with --sweep, which commits nothing. Re-run it with --threshold or "
            "--budget.",
            file=sys.stderr,
        )
        sys.exit(1)

    selected_ids = set(routing.loc[routing.selected, "custom_id"])
    hot = manifest[manifest.custom_id.isin(selected_ids)]
    dropped = hot[hot.label.isin(excluded)]
    hot = hot[~hot.label.isin(excluded)].reset_index(drop=True)

    out_path = project_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hot.to_parquet(out_path, index=False)

    capped_note = ""
    if "finish_reason" in routing.columns:
        capped = set(routing.loc[routing.finish_reason == "length", "custom_id"])
        capped_note = f", {len(capped & set(hot.custom_id))} of them token-capped"

    print(f"Wrote {len(hot)} hot resend row(s) -> {out_path}{capped_note}")
    print(f"  router selected {len(selected_ids)} of {len(routing)} scored region(s)")
    if len(dropped):
        print(f"  dropped {len(dropped)} region(s) in {sorted(excluded)}: not scored, not resampled")
    print(f"  by label: {hot.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
