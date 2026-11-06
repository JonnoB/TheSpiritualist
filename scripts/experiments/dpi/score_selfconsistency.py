"""Score an N-sample self-consistency run and test it as a GT-free quality signal.

For each base crop (identified by stripping the `__sNN` suffix from custom_id):
  - instability = mean pairwise normalised edit distance across its N samples
    (a GT-FREE measure of how much the model disagrees with itself)
  - true_spacer = mean SpACER of the samples vs the ground truth (needs GT;
    the thing we want to predict without GT)

Then reports the correlation between the two, and a bootstrap "detection
probability vs number of samples" curve: for k = 2..N, repeatedly draw k
samples, measure their instability, and see how often a genuinely bad crop
(true_spacer above a threshold) is flagged (instability above a threshold).

Usage:
    uv run scripts/experiments/dpi/score_selfconsistency.py [OPTIONS]
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "numpy", "jiwer", "cotescore"]
#
# [tool.uv.sources]
# cotescore = { path = "/home/jbantu/cotescore", editable = true }
# ///

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from cotescore.ocr import spacer, text_to_counter


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def pairwise_instability(texts):
    """Mean pairwise SpACER across a list of sample texts (GT-free)."""
    norm = [normalize(t) for t in texts]
    counters = [text_to_counter(t) for t in norm]
    # SpACER is asymmetric, so average both directions per unordered pair.
    dists = [
        0.5 * (spacer(counters[i], counters[j]) + spacer(counters[j], counters[i]))
        for i, j in combinations(range(len(counters)), 2)
    ]
    return float(np.mean(dists)) if dists else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="output/ocr_batches/legacy_column_crops/selfconsistency_160/results.csv")
    parser.add_argument("--manifest", default="data/selfconsistency_160/manifest.csv")
    parser.add_argument("--output", default="output/ocr_batches/legacy_column_crops/selfconsistency_160/instability.csv")
    parser.add_argument("--bad-threshold", type=float, default=0.5,
                        help="true_spacer above this = a genuinely bad crop we want to catch")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent.parent
    results = pd.read_csv(project_root / args.results)
    manifest = pd.read_csv(project_root / args.manifest)
    df = manifest.merge(results, on="custom_id", how="left")
    df["ocr_text"] = df["ocr_text"].fillna("")

    n_missing = df["ocr_text"].eq("").sum()
    if n_missing:
        print(f"Warning: {n_missing}/{len(df)} sample rows have empty/missing OCR text")

    per_crop = []
    for base_id, grp in df.groupby("base_custom_id"):
        texts = grp["ocr_text"].tolist()
        gt = normalize(grp["gt_text"].iloc[0])
        sample_spacers = [spacer(text_to_counter(gt), text_to_counter(normalize(t))) for t in texts]
        per_crop.append({
            "base_custom_id": base_id,
            "ssu_id": grp["ssu_id"].iloc[0],
            "n_samples": len(texts),
            "instability": pairwise_instability(texts),
            "true_spacer": float(np.mean(sample_spacers)),
        })
    crop_df = pd.DataFrame(per_crop)
    crop_df["ssu_type"] = crop_df["ssu_id"].apply(
        lambda s: "masthead" if "masthead" in s else ("other" if "other" in s else "col")
    )
    crop_df.to_csv(project_root / args.output, index=False)

    print(f"\nScored {len(crop_df)} crops.")
    sp = crop_df["instability"].rank().corr(crop_df["true_spacer"].rank())
    print(f"Spearman(instability, true_spacer) = {sp:.3f}")
    print("\nby ssu_type:")
    print(crop_df.groupby("ssu_type").agg(
        n=("base_custom_id", "count"),
        instability_mean=("instability", "mean"),
        true_spacer_mean=("true_spacer", "mean"),
    ))

    # Bootstrap detection-probability-vs-k. Flag rule: a crop's k-sample
    # instability exceeds the median instability of known-good crops by a
    # margin. We report recall (bad crops flagged) and fluke rate (good crops
    # flagged) as k grows.
    print(f"\nDetection vs #samples (bad = true_spacer > {args.bad_threshold}):")
    rng = np.random.default_rng(0)
    full = df.groupby("base_custom_id")["ocr_text"].apply(list)
    labels = crop_df.set_index("base_custom_id")["true_spacer"] > args.bad_threshold
    good_instab = crop_df.loc[~labels.values, "instability"]
    flag_thresh = float(good_instab.quantile(0.95)) if len(good_instab) else 0.0
    print(f"  flag threshold (95th pct of good crops' full-sample instability) = {flag_thresh:.3f}")
    print(f"  {'k':>3} {'recall_bad':>11} {'flag_good':>10}")
    n_total = crop_df["n_samples"].min()
    for k in [2, 3, 5, 10, 15, 20, min(30, n_total)]:
        if k > n_total:
            continue
        rec, flg = [], []
        for base_id, texts in full.items():
            if len(texts) < k:
                continue
            draws = [rng.choice(len(texts), size=k, replace=False) for _ in range(20)]
            inst = [pairwise_instability([texts[i] for i in d]) for d in draws]
            flagged_rate = np.mean([v > flag_thresh for v in inst])
            if labels[base_id]:
                rec.append(flagged_rate)
            else:
                flg.append(flagged_rate)
        print(f"  {k:>3} {np.mean(rec):>11.2f} {np.mean(flg):>10.2f}")

    print(f"\nPer-crop instability written to {project_root / args.output}")


if __name__ == "__main__":
    main()
