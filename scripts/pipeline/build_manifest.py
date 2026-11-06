"""Turn the Mask2Former prediction JSONL into the production crop manifest.

One row per predicted region, resolved against the 380/400-DPI source scans in
data/raw_files and expressed in the 300-DPI crop frame we actually send to
olmOCR. This parquet is the join key for every later stage: crop building,
batch construction, OCR results, and page reassembly.

Regions arrive as COCO RLE masks over the 120-DPI inference frame. We take each
mask's bounding box and normalise it by that frame, which makes it independent
of resolution -- crops are then cut at 300 DPI with no coordinate rescaling.

Four things are resolved here rather than downstream:

* **Source resolution.** The predictions carry a bare `filename`; the scans live
  at data/raw_files/<issue_folder>/<filename>. The index is built once and any
  unmatched filename is a hard error, so a silent partial run is impossible.

* **Scan DPI is not uniform.** 6,053 of the 6,365 scans are EXIF 400 DPI and
  312 are 380, so the resize factor is per-file `300 / dpi`. A constant factor
  would render most of the corpus at 316 DPI -- outside the band the DPI
  ablation calibrated.

* **Reading order.** Stored as the `read_order` column, which build_results.py
  sorts by when assembling pages. Pages are a mix of two- and three-column
  layouts, so the column pitch is estimated per page rather than corpus-wide
  (see `assign_reading_order`). It is also mirrored into the crop filename,
  which is redundant but makes a directory listing readable.

Boxes are flagged, never dropped: `is_degenerate` (too thin to carry text) and
`is_oversized` (long side over olmOCR's 1288 anchor) are columns, and `keep`
is the default filter applied at batch-build time. Nothing here is destructive.

Usage:
    uv run scripts/pipeline/build_manifest.py [OPTIONS]

Options:
    --predictions PATH  Prediction JSONL (default: data/spiritualist_predictions/fakenewslib_results_all_spiritualist.jsonl)
    --raw PATH          Root of the source scans (default: data/raw_files)
    --crops-dir PATH    Directory crops will be written to (default: data/crops_300)
    --output PATH       Output parquet (default: data/production/manifest.parquet)
    --target-dpi N      DPI of the crop frame (default: 300)
    --pad-px N          Padding added to every side, in target-DPI pixels (default: 8)
    --min-short-side N  Short side below this is flagged degenerate (default: 30)
    --max-long-side N   Long side above this is flagged oversized (default: 1288)
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow", "pycocotools", "numpy", "Pillow", "tqdm"]
# ///

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None

# Earlier prediction runs emitted LABEL_n against this class list; current runs
# emit the class name directly. Both are accepted.
CLASS_NAMES = ["text", "header", "headline", "list", "footnote", "table", "image"]
LABEL_MAP = {f"LABEL_{i}": name for i, name in enumerate(CLASS_NAMES)}

# Used only when a scan carries no EXIF DPI, which none currently do.
DEFAULT_DPI = 380


def index_raw_scans(raw_root: Path) -> dict:
    """Map bare filename -> (relative path, width, height, dpi) for every source scan.

    Filenames are globally unique NLS file IDs, so flattening the issue folders
    is safe. PIL only reads the header here, not the pixels.
    """
    index = {}
    paths = sorted(raw_root.rglob("*.jpg"))
    for path in tqdm(paths, desc="Indexing raw scans"):
        with Image.open(path) as img:
            width, height = img.size
            exif_dpi = img.info.get("dpi")
        dpi = int(round(exif_dpi[0])) if exif_dpi else DEFAULT_DPI
        index[path.name] = (path, width, height, dpi)
    return index


def column_grid(boxes: list, pitch: float) -> list:
    """Left edges of the page's columns, derived from its single-column text boxes.

    Only `text` boxes narrower than 1.5 pitches are used, because they are the
    ones that reliably sit flush in exactly one column. Clustering every box
    instead lets headers and headlines of intermediate width bridge the gaps
    between columns, chaining them into one cluster.
    """
    edges = sorted(
        b["bbox"]["x"] for b in boxes if b["label"] == "text" and b["bbox"]["w"] <= 1.5 * pitch
    )
    if not edges:
        edges = sorted(b["bbox"]["x"] for b in boxes)

    groups = [[edges[0]]]
    for e in edges[1:]:
        if e - groups[-1][-1] > pitch / 2:
            groups.append([e])
        else:
            groups[-1].append(e)
    return [sum(g) / len(g) for g in groups]


def column_of(box: dict, grid: list) -> int:
    """Index of the column whose left edge this box starts nearest to.

    Snapping on the left edge rather than the centre keeps a box that spans two
    columns in the column its text actually begins in.
    """
    x = box["bbox"]["x"]
    return min(range(len(grid)), key=lambda i: abs(x - grid[i]))


def assign_reading_order(boxes: list) -> list:
    """Return a reading-order index per box for one page.

    Newspaper pages break column flow at full-width elements (mastheads, section
    rules, banner headlines), so the page is first split into horizontal zones
    at every spanning box, then read column-by-column within each zone.

    The column pitch is the median width of the page's own text boxes -- pages
    in this corpus are a mix of two- and three-column layouts, so a corpus-wide
    pitch would mis-column roughly half of them.
    """
    text_widths = [b["bbox"]["w"] for b in boxes if b["label"] == "text"]
    widths = text_widths or [b["bbox"]["w"] for b in boxes]
    pitch = sorted(widths)[len(widths) // 2]

    grid = column_grid(boxes, pitch)
    spanning = [b for b in boxes if b["bbox"]["w"] > 1.5 * pitch]
    dividers = sorted(b["bbox"]["y"] for b in spanning)

    def zone_of(box):
        """Number of spanning boxes starting at or above this box's top edge."""
        y = box["bbox"]["y"]
        return sum(1 for d in dividers if d <= y)

    # A spanning box heads its own zone; everything below it reads in columns.
    keyed = []
    for i, b in enumerate(boxes):
        is_span = b["bbox"]["w"] > 1.5 * pitch
        keyed.append((i, b, zone_of(b), is_span))

    order_key = {}
    by_zone = defaultdict(list)
    for i, b, zone, is_span in keyed:
        by_zone[zone].append((i, b, is_span))

    for zone, members in by_zone.items():
        for i, b, is_span in members:
            if is_span:
                # A spanning box heads its zone; nothing below it reads before it.
                order_key[i] = (zone, 0, 0, b["bbox"]["y"], b["bbox"]["x"])
            else:
                order_key[i] = (zone, 1, column_of(b, grid), b["bbox"]["y"], b["bbox"]["x"])

    ranked = sorted(range(len(boxes)), key=lambda i: order_key[i])
    read_order = [0] * len(boxes)
    for rank, i in enumerate(ranked):
        read_order[i] = rank
    return read_order


def count_mask_overlaps(rles: list) -> int:
    """Count region pairs whose masks intersect at all.

    The segmentation is overlap-free by design, so this asserts that rather
    than fixing anything: a non-zero total means the guarantee has regressed
    and page reassembly would emit the same ink twice.
    """
    if len(rles) < 2:
        return 0
    ious = np.array(mask_utils.iou(rles, rles, [0] * len(rles)))
    return int((np.triu(ious, 1) > 0).sum())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--predictions",
        default="data/spiritualist_predictions/fakenewslib_results_all_spiritualist.jsonl",
    )
    parser.add_argument("--raw", default="data/raw_files")
    parser.add_argument("--crops-dir", default="data/crops_300")
    parser.add_argument("--output", default="data/production/manifest.parquet")
    parser.add_argument("--target-dpi", type=int, default=300)
    parser.add_argument("--pad-px", type=int, default=8)
    parser.add_argument("--min-short-side", type=int, default=30)
    parser.add_argument("--max-long-side", type=int, default=1288)
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    predictions_path = project_root / args.predictions
    output_path = project_root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_index = index_raw_scans(project_root / args.raw)
    print(f"Indexed {len(raw_index)} source scans.")
    dpi_counts = Counter(v[3] for v in raw_index.values())
    print(f"  EXIF DPI: {dict(sorted(dpi_counts.items()))}")

    # Group predictions by page: reading order is a per-page computation.
    pages = defaultdict(list)
    n_lines = 0
    for line in tqdm(
        predictions_path.open(), desc="Reading predictions", unit=" regions"
    ):
        if not line.strip():
            continue
        d = json.loads(line)
        n_lines += 1

        # Regions arrive as COCO RLE masks over the 120-DPI inference frame.
        # Normalising the derived box by that frame makes it resolution-free,
        # so it maps into the 300-DPI crop frame without rescaling.
        rle = {"size": d["rle"]["size"], "counts": d["rle"]["counts"].encode("ascii")}
        x, y, w, h = mask_utils.toBbox(rle)
        frame_w, frame_h = d["image_width"], d["image_height"]

        pages[d["filename"]].append(
            {
                "bbox": {
                    "x": x / frame_w,
                    "y": y / frame_h,
                    "w": w / frame_w,
                    "h": h / frame_h,
                },
                # How much of the box the mask actually fills. Low values are
                # ragged regions whose box necessarily pulls in neighbouring ink.
                "mask_fill": float(mask_utils.area(rle)) / max(1.0, w * h),
                "rle": rle,
                "label": LABEL_MAP.get(d["class"], d["class"]),
                "confidence": d["confidence"],
                # "extended"/"new" when fakenewslib's column fill touched the
                # mask; new regions are blocks the model never predicted.
                "column_fill": d.get("column_fill"),
            }
        )
    print(f"Read {n_lines} regions across {len(pages)} pages.")

    unknown = {b["label"] for bs in pages.values() for b in bs} - set(CLASS_NAMES)
    if unknown:
        print(f"Error: unrecognised class name(s): {sorted(unknown)}", file=sys.stderr)
        sys.exit(1)

    missing = sorted(set(pages) - set(raw_index))
    if missing:
        print(
            f"Error: {len(missing)} predicted filename(s) have no source scan under "
            f"{args.raw}, e.g. {missing[:5]}",
            file=sys.stderr,
        )
        sys.exit(1)

    crops_dir = Path(args.crops_dir)
    rows = []
    n_overlap = 0
    for filename in tqdm(sorted(pages), desc="Building rows"):
        boxes = pages[filename]
        path, raw_w, raw_h, dpi = raw_index[filename]
        issue_folder = path.parent.name
        page_id = filename.split(".")[0]

        n_overlap += count_mask_overlaps([b["rle"] for b in boxes])
        read_order = assign_reading_order(boxes)

        # The crop frame: the whole page resized to target DPI. Boxes are stored
        # normalised, so they map into it without any coordinate rescaling.
        scale = args.target_dpi / dpi
        page_w, page_h = round(raw_w * scale), round(raw_h * scale)

        for box, order in zip(boxes, read_order):
            b = box["bbox"]
            x0 = round(b["x"] * page_w) - args.pad_px
            y0 = round(b["y"] * page_h) - args.pad_px
            x1 = round((b["x"] + b["w"]) * page_w) + args.pad_px
            y1 = round((b["y"] + b["h"]) * page_h) + args.pad_px
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(page_w, x1), min(page_h, y1)
            crop_w, crop_h = x1 - x0, y1 - y0

            custom_id = f"{page_id}_{order:03d}"
            long_side = max(crop_w, crop_h)
            is_oversized = long_side > args.max_long_side

            # Judge degeneracy on the region itself, not the padded crop:
            # padding adds no text, and adding it first would lift a 20px rule
            # over a 30px threshold and buy it an inference request.
            region_short = min(round(b["w"] * page_w), round(b["h"] * page_h))
            is_degenerate = region_short < args.min_short_side

            rows.append(
                {
                    "custom_id": custom_id,
                    "page_id": page_id,
                    "filename": filename,
                    "issue_folder": issue_folder,
                    "raw_path": str(path.relative_to(project_root)),
                    "raw_w": raw_w,
                    "raw_h": raw_h,
                    "raw_dpi": dpi,
                    "page_w": page_w,
                    "page_h": page_h,
                    "label": box["label"],
                    "confidence": box["confidence"],
                    "column_fill": box["column_fill"],
                    "mask_fill": box["mask_fill"],
                    "bx": b["x"],
                    "by": b["y"],
                    "bw": b["w"],
                    "bh": b["h"],
                    "crop_x": x0,
                    "crop_y": y0,
                    "crop_w": crop_w,
                    "crop_h": crop_h,
                    "long_side": long_side,
                    "read_order": order,
                    "is_degenerate": is_degenerate,
                    "is_oversized": is_oversized,
                    "keep": not is_degenerate,
                    "crop_path": str(
                        crops_dir / issue_folder / f"{custom_id}_{box['label']}.png"
                    ),
                }
            )

    df = pd.DataFrame(rows).sort_values(["page_id", "read_order"], ignore_index=True)
    df.to_parquet(output_path, index=False)

    n = len(df)
    print(f"\nWrote {n} rows -> {output_path}")
    print(f"  pages: {df.page_id.nunique()}, issues: {df.issue_folder.nunique()}")
    print(f"  labels: {dict(df.label.value_counts())}")
    print(
        f"  degenerate (short side < {args.min_short_side}px): {df.is_degenerate.sum()} "
        f"({100 * df.is_degenerate.mean():.1f}%) -- excluded by `keep`"
    )
    print(
        f"  oversized (long side > {args.max_long_side}px): {df.is_oversized.sum()} "
        f"({100 * df.is_oversized.mean():.1f}%) -- kept, send with --no-resize"
    )
    print(f"  keep=True: {df.keep.sum()} crops to OCR")
    est_px = (df.loc[df.keep, "crop_w"] * df.loc[df.keep, "crop_h"]).sum()
    print(f"  estimated crop volume: {est_px / 1e9:.1f} Gpx (~{est_px * 0.5 / 1e9:.0f} GB as PNG)")
    print(f"  mask fill (area/box): median {df.mask_fill.median():.2f}, p10 {df.mask_fill.quantile(0.1):.2f}")
    if n_overlap:
        print(
            f"\n  WARNING: {n_overlap} region pair(s) have intersecting masks. The "
            "segmentation is overlap-free by design, so this is a regression -- "
            "page reassembly will emit the same ink twice.",
            file=sys.stderr,
        )
    else:
        print("  overlap assertion: no intersecting masks (as designed)")


if __name__ == "__main__":
    main()
