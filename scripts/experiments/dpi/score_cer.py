"""Score Doubleword OCR results against GT text and aggregate CER/SpACER by DPI.

Joins a pipeline results CSV (custom_id, ocr_text) against the DPI-variant
manifest (custom_id, page_id, ssu_id, dpi, gt_text) and computes per-row CER
and SpACER, then aggregates by DPI (and by ssu_id prefix, to separate
small-region collapse from column-text degradation).

Usage:
    uv run scripts/experiments/dpi/score_cer.py [OPTIONS]

Options:
    --results PATH    Path to results CSV (default: output/ocr_batches/legacy_column_crops/dpi_olmocr/results.csv)
    --manifest PATH   Path to DPI-variant manifest (default: data/data_crops_gt_dpi/manifest.csv)
    --output PATH     Output CSV for per-row + aggregate CER (default: output/ocr_batches/legacy_column_crops/dpi_olmocr/cer_by_dpi.csv)
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "jiwer", "cotescore"]
#
# [tool.uv.sources]
# cotescore = { path = "/home/jbantu/cotescore", editable = true }
# ///

import argparse
import re
from pathlib import Path

import pandas as pd
from jiwer import cer
from cotescore.ocr import spacer, text_to_counter


def normalize(text: str) -> str:
    """Lowercase and collapse all whitespace (incl. line breaks) to single spaces.

    Keeps CER focused on actual character-recognition errors rather than
    incidental case differences or line-wrapping differences between the GT
    transcription and the model's output formatting.
    """
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="output/ocr_batches/legacy_column_crops/dpi_olmocr/results.csv")
    parser.add_argument("--manifest", default="data/data_crops_gt_dpi/manifest.csv")
    parser.add_argument("--output", default="output/ocr_batches/legacy_column_crops/dpi_olmocr/cer_by_dpi.csv")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent.parent
    results_df = pd.read_csv(project_root / args.results)
    manifest_df = pd.read_csv(project_root / args.manifest)

    merged = manifest_df.merge(results_df, on="custom_id", how="left", validate="one_to_one")

    missing = merged["ocr_text"].isna().sum()
    if missing:
        print(f"Warning: {missing}/{len(merged)} rows have no OCR result (failed/pending requests)")

    scored = merged.dropna(subset=["ocr_text", "gt_text"]).copy()
    norm_gt = scored["gt_text"].map(normalize)
    norm_pred = scored["ocr_text"].map(normalize)
    scored["cer"] = [cer(gt, pred) for gt, pred in zip(norm_gt, norm_pred)]
    scored["spacer"] = [
        spacer(text_to_counter(gt), text_to_counter(pred)) for gt, pred in zip(norm_gt, norm_pred)
    ]
    scored["ssu_type"] = scored["ssu_id"].apply(
        lambda s: "masthead" if "masthead" in s else ("other" if "other" in s else "col")
    )

    scored.to_csv(project_root / args.output, index=False)

    print("\nCER / SpACER by DPI:")
    print(
        scored.groupby("dpi")
        .agg(
            cer_mean=("cer", "mean"),
            cer_median=("cer", "median"),
            spacer_mean=("spacer", "mean"),
            spacer_median=("spacer", "median"),
            count=("cer", "count"),
        )
        .sort_index(ascending=False)
    )

    print("\nMean CER by DPI x SSU type:")
    print(scored.groupby(["dpi", "ssu_type"])["cer"].mean().unstack())

    print("\nMean SpACER by DPI x SSU type:")
    print(scored.groupby(["dpi", "ssu_type"])["spacer"].mean().unstack())

    print(f"\nPer-row scores written to: {project_root / args.output}")


if __name__ == "__main__":
    main()
