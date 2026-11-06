"""Join a pass of downloaded OCR results back onto the crop manifest.

Runs once per pass. The cold pass covers every kept region; the hot pass covers
only the subset route.py selected, so `--manifest` differs between the two:

    cold:  --manifest data/production/manifest.parquet
           --results-root output/ocr_prod_t0
           --out data/production/results_cold.parquet

    hot:   --manifest data/production/hot_manifest.parquet
           --results-root output/ocr_prod_t1
           --out data/production/results_hot.parquet

Regions the manifest marked `keep=False` were never sent. They are retained
with a null `ocr_text` and an explicit note in `error`, rather than dropped, so
the output always accounts for every region the segmentation found. A region
that *was* sent but has no result is a loud warning: it means a batch is
missing or still downloading.

Usage:
    uv run scripts/pipeline/build_results.py [OPTIONS]

Options:
    --manifest PATH      Crop manifest parquet (default: data/production/manifest.parquet)
    --results-root PATH  Batch root containing raw/ (default: output/ocr_prod_t0)
    --out PATH           Output parquet (default: data/production/results_cold.parquet)
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow", "tqdm"]
# ///

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def load_results(raw_dir: Path) -> dict:
    """Map custom_id -> {ocr_text, finish_reason, completion_tokens, error}.

    A record carrying an error, or one that came back with no choices, is kept
    with a null `ocr_text` and the reason preserved -- never collapsed into an
    empty string, which would be indistinguishable from a blank region.

    A request sent with `n` > 1 (several completions in one request, as the
    sampling experiments do to avoid uploading each image n times) returns one
    choice per sample. Each becomes its own entry, keyed `<id>__sNN` by choice
    index -- the id a separate-request run gives its samples -- after dropping
    any `__sNN` suffix the request id already carried. Usage is per request,
    so `completion_tokens` is the request total split evenly over its choices.
    Single-choice responses, which is all production ever sends, are keyed and
    recorded exactly as before.
    """
    out_files = sorted(raw_dir.glob("*_output.jsonl"))
    if not out_files:
        print(f"Error: no *_output.jsonl found under {raw_dir}", file=sys.stderr)
        sys.exit(1)

    results = {}
    for path in tqdm(out_files, desc="Reading batch output"):
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                body = (rec.get("response") or {}).get("body") or {}
                choices = body.get("choices") or []
                if rec.get("error") or not choices:
                    # A request retried after failing has both records under
                    # raw/; whichever file is read first, the success wins.
                    prev = results.get(rec["custom_id"])
                    if prev is not None and prev["error"] is None:
                        continue
                    results[rec["custom_id"]] = {
                        "ocr_text": None,
                        "finish_reason": None,
                        "completion_tokens": None,
                        "error": str(rec.get("error") or "empty response"),
                    }
                    continue
                tokens = (body.get("usage") or {}).get("completion_tokens")
                if len(choices) == 1:
                    keyed = [(rec["custom_id"], choices[0])]
                else:
                    base = re.sub(r"__s\d+$", "", rec["custom_id"])
                    keyed = [(f"{base}__s{c.get('index', i):02d}", c) for i, c in enumerate(choices)]
                    tokens = tokens / len(choices) if tokens is not None else None
                for key, choice in keyed:
                    results[key] = {
                        "ocr_text": choice.get("message", {}).get("content"),
                        "finish_reason": choice.get("finish_reason"),
                        "completion_tokens": tokens,
                        "error": None,
                    }

    # Errors are reported in a separate file; don't let one overwrite a result
    # that already came back successfully.
    for path in sorted(raw_dir.glob("*_error.jsonl")):
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["custom_id"] in results:
                    continue
                error = rec.get("error") or (rec.get("response") or {}).get("error")
                results[rec["custom_id"]] = {
                    "ocr_text": None,
                    "finish_reason": None,
                    "completion_tokens": None,
                    "error": str(error),
                }
    return results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", default="data/production/manifest.parquet")
    parser.add_argument("--results-root", default="output/ocr_prod_t0")
    parser.add_argument("--out", default="data/production/results_cold.parquet")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    df = pd.read_parquet(project_root / args.manifest)
    results = load_results(project_root / args.results_root / "raw")
    print(f"Loaded {len(results)} result(s) against {len(df)} manifest row(s).")

    res = pd.DataFrame.from_dict(results, orient="index").rename_axis("custom_id").reset_index()
    extra = set(res.custom_id) - set(df.custom_id)
    if extra:
        print(
            f"Warning: {len(extra)} result(s) have no manifest row and are dropped, "
            f"e.g. {sorted(extra)[:3]}",
            file=sys.stderr,
        )
    df = df.merge(res, on="custom_id", how="left", validate="one_to_one")

    sent = df.keep if "keep" in df.columns else pd.Series(True, index=df.index)
    missing = df[sent & df.ocr_text.isna() & df.error.isna()]
    if len(missing):
        print(
            f"WARNING: {len(missing)} sent region(s) have no result at all -- a batch "
            f"is missing or incomplete. e.g. {list(missing.custom_id[:5])}",
            file=sys.stderr,
        )
    df.loc[~sent, "error"] = df.loc[~sent, "error"].fillna("not sent: below min size")

    out_path = project_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    chars = df.ocr_text.dropna().str.len()
    print(f"\nWrote {len(df)} rows -> {out_path}")
    print(f"  pages: {df.page_id.nunique()}, issues: {df.issue_folder.nunique()}")
    print(f"  with text: {int(df.ocr_text.notna().sum())}, without: {int(df.ocr_text.isna().sum())}")
    if len(chars):
        print(
            f"  characters: {int(chars.sum()):,} total, median {int(chars.median())} "
            f"per region, max {int(chars.max()):,}"
        )
    print(f"  blank text: {int((chars == 0).sum())}")
    print(f"  hit the token cap: {int((df.finish_reason == 'length').sum())}")
    n_err = int(df.error.notna().sum() - (~sent).sum())
    print(f"  request errors: {n_err}")


if __name__ == "__main__":
    main()
