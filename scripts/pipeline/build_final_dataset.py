"""Merge the cold and hot passes into the deliverable dataset.

Each region's text comes from the routed temperature-1 resample where one
exists, and from the original greedy decode otherwise:

    hot > cold

There is no ground truth at production time, so there is nothing to choose
between cold and hot on -- selection happened at routing, and the hot output is
taken as the better one by construction.

The discarded cold text is deliberately not carried here. This artifact is the
corpus a reader consumes; the cold/hot comparison the paper needs lives in
results_cold.parquet and results_hot.parquet, which are kept.

Regions with no text at all -- the slivers below the minimum size, which were
never sent -- are dropped, since they contribute nothing to a page. The count
is reported so the drop is visible rather than silent.

Usage:
    uv run scripts/pipeline/build_final_dataset.py [OPTIONS]

Options:
    --cold PATH        Cold results (default: data/production/results_cold.parquet)
    --hot PATH         Hot results (default: data/production/results_hot.parquet)
    --routing PATH     Routing scores (default: data/production/routing.parquet)
    --out PATH         Output parquet (default: data/production/final_dataset.parquet)
    --text-dir PATH    Also write per-page plain text here (default: off)
    --allow-missing-hot  Build from the cold pass alone (for a dry run before the resend)
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow", "tqdm"]
# ///

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

KEEP_COLS = [
    "custom_id", "page_id", "filename", "issue_folder", "raw_path",
    "page_w", "page_h", "read_order", "label", "confidence",
    "bx", "by", "bw", "bh", "crop_w", "crop_h",
]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cold", default="data/production/results_cold.parquet")
    parser.add_argument("--hot", default="data/production/results_hot.parquet")
    parser.add_argument("--routing", default="data/production/routing.parquet")
    parser.add_argument("--out", default="data/production/final_dataset.parquet")
    parser.add_argument("--text-dir")
    parser.add_argument("--allow-missing-hot", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    cold = pd.read_parquet(project_root / args.cold)

    hot_path = project_root / args.hot
    if hot_path.exists():
        hot = pd.read_parquet(hot_path)[["custom_id", "ocr_text"]].rename(
            columns={"ocr_text": "hot_text"}
        )
        print(f"Hot pass: {len(hot)} row(s), {int(hot.hot_text.notna().sum())} with text.")
    elif args.allow_missing_hot:
        print(f"No hot results at {hot_path}; building from the cold pass alone.")
        hot = pd.DataFrame({"custom_id": pd.Series(dtype=object), "hot_text": pd.Series(dtype=object)})
    else:
        print(
            f"Error: no hot results at {hot_path}. Run the resend pass first, or pass "
            "--allow-missing-hot to build from the cold pass alone.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = cold.merge(hot, on="custom_id", how="left", validate="one_to_one")

    # Precedence: the routed temperature-1 resample where it exists, otherwise
    # the original greedy decode.
    df["text"] = df.ocr_text
    df["source"] = "cold"
    got_hot = df.hot_text.notna()
    df.loc[got_hot, "text"] = df.loc[got_hot, "hot_text"]
    df.loc[got_hot, "source"] = "hot"

    routing_path = project_root / args.routing
    if routing_path.exists():
        routing = pd.read_parquet(routing_path)[["custom_id", "p_catastrophe", "selected"]]
        df = df.merge(routing, on="custom_id", how="left", validate="one_to_one")
        # Every selected region should have come back from the hot pass. One
        # that did not is falling back to the cold text the router flagged as
        # collapsed, which is the outcome routing exists to prevent.
        stranded = int((df.selected.fillna(False) & df.hot_text.isna()).sum())
        if stranded:
            print(
                f"  WARNING: {stranded} region(s) were selected for resend but have no "
                "hot result; they fall back to the cold text the router flagged.",
                file=sys.stderr,
            )
    else:
        df["p_catastrophe"] = pd.NA
        df["selected"] = False

    n_before = len(df)
    df = df[df.text.notna()].reset_index(drop=True)
    dropped = n_before - len(df)

    out_cols = KEEP_COLS + ["text", "source", "p_catastrophe"]
    final = df[out_cols].sort_values(["page_id", "read_order"], ignore_index=True)

    out_path = project_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_parquet(out_path, index=False)

    chars = final.text.str.len()
    print(f"\nWrote {len(final)} region(s) -> {out_path}")
    print(f"  dropped {dropped} region(s) with no text (never sent)")
    print(f"  pages: {final.page_id.nunique()}, issues: {final.issue_folder.nunique()}")
    print(f"  source: {dict(final.source.value_counts())}")
    print(f"  characters: {int(chars.sum()):,} total, median {int(chars.median())} per region")

    if not args.text_dir:
        return

    text_dir = project_root / args.text_dir
    for (issue_folder, page_id), group in tqdm(
        final.groupby(["issue_folder", "page_id"], sort=True), desc="Writing page text"
    ):
        out_dir = text_dir / issue_folder
        out_dir.mkdir(parents=True, exist_ok=True)
        body = "\n\n".join(
            t for t in group.sort_values("read_order").text if isinstance(t, str) and t.strip()
        )
        (out_dir / f"{page_id}.txt").write_text(body)
    print(f"Wrote {final.page_id.nunique()} page text file(s) -> {text_dir}")


if __name__ == "__main__":
    main()
