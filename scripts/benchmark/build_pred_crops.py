"""Cut mask-shaped crops of the Mask2Former benchmark predictions, ready for OCR.

The benchmark is the 50 ground-truth pages, held out of the production corpus.
Predictions arrive as COCO RLE masks over a 992x1403 inference frame, which is
exactly a 120-DPI downsample of data/spiritualist_images_original (2479x3508,
300 DPI) -- the same frame the GT SSU boxes, the GT character positions and the
GT-region OCR crops all live in. So one scale factor per axis is the whole
coordinate story: no registration, no per-file DPI resolution (unlike the
production pipeline, whose raw_files scans are a different scan of the pages).

Crops are *mask-shaped*, not bounding boxes. Mask fill runs 0.45-0.87, so a
bbox crop would hand olmOCR a slab of the neighbouring column that the model
never claimed. We cut the mask's bounding box and then fill everything outside
the mask, so the OCR sees exactly the region the segmentation asserted.

The fill is the crop's own paper tone (90th-percentile intensity inside the
mask) rather than white: these are sepia newsprint scans, and a pure-white
surround introduces a hard high-contrast edge that olmOCR can read as a table
rule. `--fill white` is available for comparison.

Masks are dilated by `--dilate-px` (default 1, at 120 DPI, so ~2.5 px at 300
DPI) before use. A mask boundary quantised at 120 DPI clips ascenders and
descenders that the model plainly meant to include; one pixel recovers them.

**The dilated mask is written back into the manifest as RLE.** SpACER's parsing
term R is the set of GT characters falling inside the predicted regions, and it
is only meaningful if "the predicted region" means the same thing there as it
did here -- otherwise the mask-versus-bbox difference silently reappears as
interaction error. The scoring notebook decodes `rle_counts` from this manifest
rather than re-deriving the geometry.

Nothing is dropped. `is_degenerate` and `is_oversized` are recorded as columns
and `keep` defaults to True for every region: a region withheld from OCR is
indistinguishable, downstream, from a region the parser lost, which is
precisely the quantity being measured.

`--exclude-labels` is the one exception, for classes the ground truth never
transcribed at all -- tables, in this corpus. Their OCR text has no reference
behind it, so it can only land in S as insertions. It sets `keep=False`, which
`build_batch.py` honours, and **only makes sense before a batch is submitted**:
`build_results.py` stamps "not sent" on `keep=False` rows, so flipping the flag
after the fact would misdescribe regions that were sent. To exclude a class
from an analysis whose batch has already gone out, filter it in the notebook
instead -- the manifest records what was sent, the notebook records what was
scored.

Usage:
    uv run scripts/benchmark/build_pred_crops.py [OPTIONS]

Options:
    --predictions PATH  Prediction JSONL (default: data/spiritualist_benchmark_predictions.jsonl)
    --images PATH       300-DPI page images (default: data/spiritualist_images_original)
    --gt-bboxes PATH    GT SSU boxes, used only to mark which pages are scorable
                        (default: data/spiritualist_gt_ssu_bboxes.csv)
    --gt-mapping PATH   Page -> NLS folder mapping (default: data/gt_file_date_mapping.csv)
    --output PATH       Crop root (default: data/crops_benchmark)
    --manifest PATH     Output manifest (default: data/benchmark_spacer/pred_regions.parquet)
    --geometry MODE     'mask' fills outside the mask; 'bbox' keeps the whole
                        bounding box (default: mask)
    --fill MODE         Off-mask fill: 'paper' or 'white' (default: paper)
    --dilate-px N       Mask dilation in 120-DPI pixels (default: 1)
    --min-short-side N  Short side below this is flagged degenerate, in 300-DPI px (default: 30)
    --max-long-side N   Long side above this is flagged oversized (default: 1288)
    --exclude-labels L  Comma-separated classes to mark keep=False, e.g. 'table'.
                        Set this before submitting, never after (default: none)
    --limit-pages N     Only process the first N pages (dry run)
    --force             Rewrite crops that already exist
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow", "pycocotools", "numpy", "Pillow", "scipy", "tqdm"]
# ///

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils
from scipy import ndimage
from tqdm import tqdm

# Reading order comes from the production definition rather than a second copy:
# pages here are the same two- and three-column newspaper layouts, and a
# divergent ordering would show up only as garbled page text, never as an error.
sys.path.insert(0, str(Path(__file__).parent.parent / "pipeline"))
from build_manifest import assign_reading_order  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def decode_rle(rle: dict) -> np.ndarray:
    """Decode one COCO RLE dict into a 2-D bool mask."""
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode()}).astype(bool)


def encode_rle(mask: np.ndarray) -> str:
    """Encode a 2-D bool mask as COCO RLE counts (ASCII)."""
    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return encoded["counts"].decode("ascii")


def build_page(
    page_img: np.ndarray,
    regions: list[dict],
    dilate_px: int,
    geometry: str,
    fill_mode: str,
) -> list[dict]:
    """Cut every region on one page. Returns per-region crop arrays plus geometry.

    The page is decoded once by the caller; masks are dilated, upscaled to the
    300-DPI frame by nearest-neighbour (the same decision boundary the returned
    RLE encodes), and applied.
    """
    page_h, page_w = page_img.shape
    out = []

    for pred_id, rec in enumerate(regions):
        mask = decode_rle(rec["rle"])
        if dilate_px:
            mask = ndimage.binary_dilation(
                mask, structure=ndimage.generate_binary_structure(2, 2), iterations=dilate_px
            )

        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if not len(rows) or not len(cols):
            continue  # an empty mask has no geometry to record
        by, bx = int(rows[0]), int(cols[0])
        bh, bw = int(rows[-1] - rows[0] + 1), int(cols[-1] - cols[0] + 1)

        rle_h, rle_w = mask.shape
        sx, sy = page_w / rle_w, page_h / rle_h

        x0 = max(0, int(np.floor(bx * sx)))
        y0 = max(0, int(np.floor(by * sy)))
        x1 = min(page_w, int(np.ceil((bx + bw) * sx)))
        y1 = min(page_h, int(np.ceil((by + bh) * sy)))
        if x1 <= x0 or y1 <= y0:
            continue

        crop = page_img[y0:y1, x0:x1]

        # Upscale just the mask's bbox window to the crop's pixel extent.
        window = mask[by : by + bh, bx : bx + bw]
        mask_crop = np.array(
            Image.fromarray(window.astype(np.uint8) * 255).resize(
                (x1 - x0, y1 - y0), Image.NEAREST
            )
        ).astype(bool)

        inside = crop[mask_crop]
        if geometry == "mask" and inside.size:
            fill = 255 if fill_mode == "white" else int(np.percentile(inside, 90))
            crop = np.where(mask_crop, crop, np.uint8(fill))
            fill_used = fill
        else:
            fill_used = None

        out.append(
            {
                "pred_id": pred_id,
                "label": rec["class"],
                "confidence": rec["confidence"],
                "crop": crop,
                "rle_h": rle_h,
                "rle_w": rle_w,
                "rle_counts": encode_rle(mask),
                "bx": bx,
                "by": by,
                "bw": bw,
                "bh": bh,
                "crop_x": x0,
                "crop_y": y0,
                "crop_w": x1 - x0,
                "crop_h": y1 - y0,
                "mask_px_120": int(mask.sum()),
                "mask_fill": float(mask.sum() / (bw * bh)),
                "fill_value": fill_used,
            }
        )

    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="data/spiritualist_benchmark_predictions.jsonl")
    parser.add_argument("--images", default="data/spiritualist_images_original")
    parser.add_argument("--gt-bboxes", default="data/spiritualist_gt_ssu_bboxes.csv")
    parser.add_argument("--gt-mapping", default="data/gt_file_date_mapping.csv")
    parser.add_argument("--output", default="data/crops_benchmark")
    parser.add_argument("--manifest", default="data/benchmark_spacer/pred_regions.parquet")
    parser.add_argument("--geometry", choices=["mask", "bbox"], default="mask")
    parser.add_argument("--fill", choices=["paper", "white"], default="paper")
    parser.add_argument("--dilate-px", type=int, default=1)
    parser.add_argument("--min-short-side", type=int, default=30)
    parser.add_argument("--max-long-side", type=int, default=1288)
    parser.add_argument(
        "--exclude-labels",
        default="",
        help="Comma-separated classes to mark keep=False. Pre-submission only.",
    )
    parser.add_argument("--limit-pages", type=int, help="Only process the first N pages (dry run)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    excluded = {lbl.strip() for lbl in args.exclude_labels.split(",") if lbl.strip()}

    project_root = Path(__file__).parent.parent.parent
    images_dir = project_root / args.images
    crops_root = project_root / args.output
    manifest_path = project_root / args.manifest

    by_page: dict[str, list[dict]] = defaultdict(list)
    with (project_root / args.predictions).open() as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                by_page[rec["filename"]].append(rec)
    print(f"Loaded {sum(len(v) for v in by_page.values()):,} regions over {len(by_page)} page(s).")

    # Pages without GT annotations can be cropped and OCR'd but never scored;
    # mark them rather than dropping them, so the manifest matches the batch.
    gt_pages = set(pd.read_csv(project_root / args.gt_bboxes)["page_id"].unique())
    mapping = pd.read_csv(project_root / args.gt_mapping)
    issue_of = dict(zip(mapping["filename"], mapping["nls_folder"].astype(str)))

    rows = []
    n_written = n_skipped = 0

    pages = sorted(by_page)[: args.limit_pages] if args.limit_pages else sorted(by_page)
    for filename in tqdm(pages, desc="Pages"):
        page_id = Path(filename).stem
        image_path = images_dir / f"{page_id}.jpg"
        if not image_path.exists():
            tqdm.write(f"Warning: page image not found, skipping: {image_path}")
            continue

        page_img = np.array(Image.open(image_path).convert("L"))
        page_dir = crops_root / page_id
        page_dir.mkdir(parents=True, exist_ok=True)

        page_regions = build_page(
            page_img, by_page[filename], args.dilate_px, args.geometry, args.fill
        )
        # assign_reading_order works in normalised coordinates; the mask frame
        # normalises to the same page as the 300-DPI crop frame.
        read_order = assign_reading_order(
            [
                {
                    "label": r["label"],
                    "bbox": {
                        "x": r["bx"] / r["rle_w"],
                        "y": r["by"] / r["rle_h"],
                        "w": r["bw"] / r["rle_w"],
                        "h": r["bh"] / r["rle_h"],
                    },
                }
                for r in page_regions
            ]
        )

        for region, order in zip(page_regions, read_order):
            crop = region.pop("crop")
            custom_id = f"{page_id}_r{region['pred_id']:03d}_{region['label']}"
            crop_path = page_dir / f"{custom_id}.png"
            if args.force or not crop_path.exists():
                Image.fromarray(crop).save(crop_path, optimize=True)
                n_written += 1
            else:
                n_skipped += 1

            short_side = min(region["crop_w"], region["crop_h"])
            long_side = max(region["crop_w"], region["crop_h"])
            rows.append(
                {
                    "custom_id": custom_id,
                    # build_batch.py resolves crop_path against the project root.
                    "crop_path": os.path.relpath(crop_path, project_root),
                    "page_id": page_id,
                    "filename": filename,
                    "issue_folder": issue_of.get(filename, "unknown"),
                    "raw_path": os.path.relpath(image_path, project_root),
                    "read_order": int(order),
                    "page_w": int(page_img.shape[1]),
                    "page_h": int(page_img.shape[0]),
                    "has_gt": page_id in gt_pages,
                    "geometry": args.geometry,
                    "fill_mode": args.fill,
                    "dilate_px": args.dilate_px,
                    "long_side": long_side,
                    "is_degenerate": short_side < args.min_short_side,
                    "is_oversized": long_side > args.max_long_side,
                    "keep": region["label"] not in excluded,
                    **region,
                }
            )

    df = pd.DataFrame(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(manifest_path, index=False)

    print(f"\nWrote {len(df):,} rows -> {manifest_path}")
    print(f"  crops: {n_written:,} written, {n_skipped:,} already present -> {crops_root}")
    print(f"  pages: {df.page_id.nunique()} ({int(df.has_gt.sum()):,} regions on scorable pages)")
    print(f"  labels: {df.label.value_counts().to_dict()}")
    print(f"  mask fill: median {df.mask_fill.median():.2f}, min {df.mask_fill.min():.2f}")
    print(
        f"  300-DPI long side: median {int(df.long_side.median())}, "
        f"max {int(df.long_side.max())}; {int(df.is_oversized.sum()):,} over "
        f"{args.max_long_side} (sent unresized)"
    )
    print(f"  degenerate (short side < {args.min_short_side}px): {int(df.is_degenerate.sum())}")
    if excluded:
        print(f"  excluded from OCR ({', '.join(sorted(excluded))}): {int((~df.keep).sum())}")
    mb = sum(p.stat().st_size for p in crops_root.rglob("*.png")) / 1e6
    print(f"  crop bytes on disk: {mb:,.0f} MB (~{mb * 4 / 3:,.0f} MB base64 in batch input)")


if __name__ == "__main__":
    main()
