#!/usr/bin/env python3
"""Draw the current and recovered reading orders side by side, to check by eye.

Numbers and the pink line show the order. Regions split by frame recovery are drawn
as their parts in the right panel. Boxes are red for text, blue for headers and
headlines, and green for anything else.

Page ids like 0048_p048 are GT pages, recovered here from the benchmark regions.
Anything else is a production page, whose right panel is the built frames manifest,
so it shows exactly what the OCR will get.

Usage:
    uv run scripts/experiments/reading_order/render_frame_order.py 137205908 0048_p048
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "pipeline"))

from build_manifest import assign_reading_order  # noqa: E402
from frame_recovery import recover  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

OUT_DIR = ROOT / "output" / "reading_order_check"
PANEL_WIDTH = 1000
HEADER_PX = 50
RED, BLUE, GREEN = (214, 39, 40), (31, 119, 180), (44, 160, 44)
LINE = (255, 0, 200, 190)


def decode(row) -> np.ndarray:
    rle = {"size": [int(row.rle_h), int(row.rle_w)], "counts": row.rle_counts.encode()}
    return mask_utils.decode(rle).astype(bool)


def box_of(mask: np.ndarray) -> dict:
    height, width = mask.shape
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    return {
        "x": cols[0] / width,
        "y": rows[0] / height,
        "w": (cols[-1] - cols[0] + 1) / width,
        "h": (rows[-1] - rows[0] + 1) / height,
    }


def panel(page: Image.Image, read: list[dict], title: str, fonts: tuple) -> Image.Image:
    """Draw regions on the page. `read` holds label and bbox dicts in reading order."""
    number_font, title_font = fonts
    image = page.convert("RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image, "RGBA")

    centres = []
    for region in read:
        b = region["bbox"]
        x0, y0 = b["x"] * width, b["y"] * height
        x1, y1 = (b["x"] + b["w"]) * width, (b["y"] + b["h"]) * height
        label = region["label"]
        colour = RED if label == "text" else BLUE if label in ("header", "headline") else GREEN
        draw.rectangle([x0, y0, x1, y1], outline=colour + (220,), width=2)
        centres.append(((x0 + x1) / 2, (y0 + y1) / 2))

    for start, end in zip(centres, centres[1:]):
        draw.line([start, end], fill=LINE, width=3)
    for rank, (x, y) in enumerate(centres, 1):
        left, top, right, bottom = draw.textbbox((x, y), str(rank), font=number_font, anchor="mm")
        draw.rectangle([left - 3, top - 2, right + 3, bottom + 2], fill=(255, 255, 255, 235))
        draw.text((x, y), str(rank), fill=(0, 0, 0), font=number_font, anchor="mm")

    out = Image.new("RGB", (width, height + HEADER_PX), "white")
    out.paste(image, (0, HEADER_PX))
    ImageDraw.Draw(out).text((10, 8), title, fill=(0, 0, 0), font=title_font)
    return out


def render(page_id: str, rows: pd.DataFrame, built: pd.DataFrame, fonts: tuple) -> Path:
    decoded = [(decode(r), r.label, r.confidence) for r in rows.itertuples()]
    decoded = [region for region in decoded if region[0].any()]
    masks, labels, confidences = (list(values) for values in zip(*decoded))
    regions = [{"label": label, "bbox": box_of(mask)} for mask, label, _ in decoded]

    current = np.argsort(assign_reading_order(regions))
    if built.empty:
        layout = recover(masks, labels, confidences)
        units = [
            {"label": u.label, "bbox": {"x": u.x, "y": u.y, "w": u.w, "h": u.h}} for u in layout.units
        ]
        n_split = len(layout.split_regions())
    else:
        built = built.sort_values("read_order")
        units = [
            {"label": r.label, "bbox": {"x": r.bx, "y": r.by, "w": r.bw, "h": r.bh}}
            for r in built.itertuples()
        ]
        n_split = built[built.is_piece].source_region.nunique()

    page = Image.open(ROOT / rows.raw_path.iloc[0]).convert("L")
    page = page.resize((PANEL_WIDTH, int(PANEL_WIDTH * page.height / page.width)))
    left = panel(page, [regions[i] for i in current], f"CURRENT  {page_id}", fonts)
    right = panel(page, units, f"FRAMES  split regions: {n_split}", fonts)

    combined = Image.new("RGB", (left.width * 2 + 20, left.height), "white")
    combined.paste(left, (0, 0))
    combined.paste(right, (left.width + 20, 0))
    path = OUT_DIR / f"{page_id}.jpg"
    combined.save(path, quality=85)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("page_ids", nargs="+")
    args = parser.parse_args()

    columns = ["page_id", "raw_path", "label", "confidence", "rle_h", "rle_w", "rle_counts"]
    production = pd.read_parquet(ROOT / "data/production_240_mask/manifest.parquet", columns=columns)
    benchmark = pd.read_parquet(ROOT / "data/benchmark_spacer/pred_regions.parquet", columns=columns)
    frames = pd.read_parquet(
        ROOT / "data/production_240_frames/manifest.parquet",
        columns=["page_id", "label", "read_order", "source_region", "is_piece", "bx", "by", "bw", "bh"],
    )

    fonts = (
        ImageFont.truetype("DejaVuSans-Bold.ttf", 22),
        ImageFont.truetype("DejaVuSans-Bold.ttf", 30),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for page_id in args.page_ids:
        source = benchmark if "_p" in page_id else production
        print(render(page_id, source[source.page_id == page_id], frames[frames.page_id == page_id], fonts))


if __name__ == "__main__":
    main()
