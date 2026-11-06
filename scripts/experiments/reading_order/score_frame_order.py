#!/usr/bin/env python3
"""Score reading orders on the GT pages by the SSU structure they preserve.

The GT has no annotated reading order, and the order of unrelated blocks is
genuinely ambiguous, so no total order is scored. Each region joins the GT SSU
holding at least half its mask area, and three local constraints are checked:

    top to bottom   consecutive regions of an SSU read downwards
    unbroken        an SSU's regions are not split by another SSU
    article order   ssu_<n>_col_<k> reads before ssu_<n>_col_<k+1>

The GT pages are all 3- or 4-column, so this says nothing about the 2-column
pages that dominate production; those still need checking by eye.

Reads:
  data/benchmark_spacer/pred_regions.parquet
  data/spiritualist_gt_ssu_bboxes.csv

Usage:
    uv run scripts/experiments/reading_order/score_frame_order.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "pipeline"))

from build_manifest import assign_reading_order  # noqa: E402
from frame_recovery import recover  # noqa: E402

MIN_SSU_SHARE = 0.5
Y_TOLERANCE = 0.005  # boxes side by side in an SSU can start at almost the same y


def decode(row) -> np.ndarray:
    rle = {"size": [int(row.rle_h), int(row.rle_w)], "counts": row.rle_counts.encode()}
    return mask_utils.decode(rle).astype(bool)


def normalised_box(mask: np.ndarray) -> dict:
    height, width = mask.shape
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    return {
        "x": cols[0] / width,
        "y": rows[0] / height,
        "w": (cols[-1] - cols[0] + 1) / width,
        "h": (rows[-1] - rows[0] + 1) / height,
    }


def assign_ssu(mask: np.ndarray, ssus: pd.DataFrame) -> str | None:
    """The SSU holding most of this mask, if it holds at least MIN_SSU_SHARE."""
    height, width = mask.shape
    area: dict[str, int] = {}
    for ssu in ssus.itertuples():
        x0 = int(ssu.x / ssu.image_width * width)
        x1 = int((ssu.x + ssu.width) / ssu.image_width * width)
        y0 = int(ssu.y / ssu.image_height * height)
        y1 = int((ssu.y + ssu.height) / ssu.image_height * height)
        area[ssu.ssu_id] = area.get(ssu.ssu_id, 0) + int(mask[y0:y1, x0:x1].sum())
    best = max(area, key=area.get)
    return best if area[best] / mask.sum() >= MIN_SSU_SHARE else None


def check(ranks: np.ndarray, ssu: list, tops: list) -> dict:
    """Passed and total counts for the three constraints on one page."""
    read = [i for i in np.argsort(ranks) if ssu[i]]
    sequence = [ssu[i] for i in read]
    position = {i: n for n, i in enumerate(read)}
    counts = dict.fromkeys(
        ["down_ok", "down_n", "unbroken_ok", "unbroken_n", "article_ok", "article_n"], 0
    )

    articles: dict[str, list] = {}
    for name in set(sequence):
        members = [i for i in read if ssu[i] == name]
        for a, b in zip(members, members[1:]):
            counts["down_ok"] += tops[a] <= tops[b] + Y_TOLERANCE
            counts["down_n"] += 1
        if len(members) > 1:
            runs = sum(a == name and b != name for a, b in zip(sequence, sequence[1:]))
            runs += sequence[-1] == name
            counts["unbroken_ok"] += runs == 1
            counts["unbroken_n"] += 1
        match = re.match(r"ssu_(.+)_col_(\d+)$", name)
        if match:
            articles.setdefault(match.group(1), []).append((int(match.group(2)), name))

    for segments in articles.values():
        segments.sort()
        for (_, first), (_, second) in zip(segments, segments[1:]):
            for a in (i for i in read if ssu[i] == first):
                for b in (i for i in read if ssu[i] == second):
                    counts["article_ok"] += position[a] < position[b]
                    counts["article_n"] += 1
    return counts


def main() -> None:
    regions = pd.read_parquet(ROOT / "data/benchmark_spacer/pred_regions.parquet")
    regions = regions[regions.has_gt]
    gt = pd.read_csv(ROOT / "data/spiritualist_gt_ssu_bboxes.csv")

    rows = []
    for page_id, page in regions.groupby("page_id"):
        ssus = gt[gt.page_id == page_id]
        if ssus.empty:
            continue
        decoded = [(decode(r), r.label, r.confidence) for r in page.itertuples()]
        masks, labels, confidences = (list(v) for v in zip(*[d for d in decoded if d[0].any()]))
        labelled = [
            {"label": label, "bbox": normalised_box(mask)} for label, mask in zip(labels, masks)
        ]
        ssu = [assign_ssu(mask, ssus) for mask in masks]
        tops = [b["bbox"]["y"] for b in labelled]
        for name, ranks in (
            ("current", np.array(assign_reading_order(labelled))),
            ("frames", recover(masks, labels, confidences).region_ranks()),
        ):
            rows.append({"page": page_id, "version": name, **check(ranks, ssu, tops)})

    totals = pd.DataFrame(rows).groupby("version").sum(numeric_only=True)
    print(f"{len(rows) // 2} pages")
    print(
        pd.DataFrame(
            {
                "top to bottom": totals.down_ok / totals.down_n,
                "unbroken": totals.unbroken_ok / totals.unbroken_n,
                "article order": totals.article_ok / totals.article_n,
            }
        ).round(4)
    )


if __name__ == "__main__":
    main()
