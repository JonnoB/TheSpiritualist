"""Cut mask-shaped 240 DPI crops from the corrected, column-filled predictions.

frame_recovery.py sets the reading order and decides which regions are split, so a
crop here is a unit of the recovered frame: a whole region, or one piece of a region
that breached a gutter. Each piece is dilated on its own, so pieces cannot rejoin.
source_region ties the pieces of a region together.

Crops follow scripts/benchmark/build_pred_crops.py: each mask is dilated by 1 px at
120 DPI, the crop is the dilated mask's box, and everything outside the mask is
filled with the crop's own paper tone (the 90th percentile inside the mask), so
the OCR sees only the region the segmentation asserted. NOTES.md has the evidence
for that dilation. Crops are greyscale, cut from the page resized to 240 DPI as
build_crops.py does.

The size flags use the undilated mask, as build_manifest.py does.
The manifest keeps the columns build_batch.py and upload_images.py read, plus the
dilated mask as RLE, so scoring can decode the region the OCR actually saw.

Reads data/production_240_mask/predictions.jsonl.
Writes data/production_240_frames/manifest.parquet and data/crops_240_frames/.

Usage:
    uv run scripts/pipeline/build_mask_crops_240.py [--workers 12] [--limit-pages N]
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "pyarrow", "pillow", "pycocotools", "scipy", "tqdm"]
# ///

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils
from scipy import ndimage
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
from build_manifest import LABEL_MAP  # noqa: E402
from frame_recovery import recover  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

MASK_DIR = PROJECT_ROOT / "data" / "production_240_mask"
OUT_DIR = PROJECT_ROOT / "data" / "production_240_frames"
CROPS = Path("data/crops_240_frames")
BOX_MANIFEST = PROJECT_ROOT / "data" / "production_240" / "manifest.parquet"
DILATE_PX = 1  # at 120 DPI
MIN_SHORT_SIDE = 24  # 30 px at 300 DPI, the threshold the 240 DPI box manifest used
MAX_LONG_SIDE = 1288
STRUCTURE = ndimage.generate_binary_structure(2, 2)


def extent(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)


def build_page(item: tuple) -> list[dict]:
    page, records = item
    frame_w, frame_h = records[0]["image_width"], records[0]["image_height"]
    page_w, page_h = page["page_w"], page["page_h"]
    sx, sy = page_w / frame_w, page_h / frame_h

    regions = []
    for r in records:
        rle = {"size": r["rle"]["size"], "counts": r["rle"]["counts"].encode()}
        mask = mask_utils.decode(rle).astype(bool)
        if not mask.any():
            continue
        regions.append({
            "mask": mask,
            "label": LABEL_MAP.get(r["class"], r["class"]),
            "confidence": r["confidence"],
            "column_fill": r.get("column_fill"),
        })
    # Regions added by column fill have no model confidence, so count as not confident.
    layout = recover(
        [r["mask"] for r in regions], [r["label"] for r in regions], [r["confidence"] or 0.0 for r in regions]
    )

    image = Image.open(PROJECT_ROOT / page["raw_path"]).convert("L")
    if image.size != (page_w, page_h):
        image = image.resize((page_w, page_h), Image.LANCZOS)
    pixels = np.asarray(image)

    rows = []
    for rank, unit in enumerate(layout.units):
        region = regions[unit.region]
        x, y, w, h = extent(unit.mask)
        b = {"x": x / frame_w, "y": y / frame_h, "w": w / frame_w, "h": h / frame_h}
        dilated = ndimage.binary_dilation(unit.mask, structure=STRUCTURE, iterations=DILATE_PX)
        bx, by, bw, bh = extent(dilated)
        x0, y0 = max(0, int(np.floor(bx * sx))), max(0, int(np.floor(by * sy)))
        x1, y1 = min(page_w, int(np.ceil((bx + bw) * sx))), min(page_h, int(np.ceil((by + bh) * sy)))
        if x1 <= x0 or y1 <= y0:
            continue

        window = dilated[by : by + bh, bx : bx + bw]
        shape = np.array(
            Image.fromarray(window.astype(np.uint8) * 255).resize((x1 - x0, y1 - y0), Image.NEAREST)
        ).astype(bool)
        crop = pixels[y0:y1, x0:x1]
        fill = int(np.percentile(crop[shape], 90)) if shape.any() else 255
        crop = np.where(shape, crop, np.uint8(fill))

        custom_id = f"{page['page_id']}_{rank:03d}"
        crop_path = CROPS / page["issue_folder"] / f"{custom_id}_{region['label']}.png"
        out_path = PROJECT_ROOT / crop_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop).save(out_path, format="PNG")

        short = min(round(b["w"] * page_w), round(b["h"] * page_h))
        long_side = max(x1 - x0, y1 - y0)
        rle = mask_utils.encode(np.asfortranarray(dilated.astype(np.uint8)))
        rows.append({
            **{k: page[k] for k in ("page_id", "filename", "issue_folder", "raw_path", "raw_w", "raw_h",
                                    "raw_dpi", "page_w", "page_h", "x_stretch", "y_stretch")},
            "custom_id": custom_id,
            "label": region["label"],
            "confidence": region["confidence"],
            "column_fill": region["column_fill"],
            "mask_fill": float(unit.mask.sum()) / (w * h),
            "bx": b["x"], "by": b["y"], "bw": b["w"], "bh": b["h"],
            "crop_x": x0, "crop_y": y0, "crop_w": x1 - x0, "crop_h": y1 - y0,
            "long_side": long_side,
            "read_order": rank,
            "source_region": unit.region,
            "is_piece": unit.is_piece,
            "is_top_matter": rank < layout.n_top,
            "is_degenerate": short < MIN_SHORT_SIDE,
            "is_oversized": long_side > MAX_LONG_SIDE,
            "keep": short >= MIN_SHORT_SIDE,
            "crop_path": str(crop_path),
            "fill_value": fill,
            "rle_h": frame_h, "rle_w": frame_w,
            "rle_counts": rle["counts"].decode("ascii"),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit-pages", type=int)
    parser.add_argument("--output", default=str(OUT_DIR / "manifest.parquet"))
    args = parser.parse_args()

    box = pd.read_parquet(BOX_MANIFEST, columns=[
        "filename", "page_id", "issue_folder", "raw_path", "raw_w", "raw_h", "raw_dpi", "page_w", "page_h",
    ]).drop_duplicates("filename").set_index("filename")
    stretch = pd.read_parquet(MASK_DIR.parent / "production_240" / "page_registration.parquet").set_index("filename")

    pages = defaultdict(list)
    with (MASK_DIR / "predictions.jsonl").open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                pages[r["filename"]].append(r)

    items = []
    for filename, records in pages.items():
        page = {**box.loc[filename].to_dict(), "filename": filename,
                "x_stretch": float(stretch.x_stretch[filename]), "y_stretch": float(stretch.y_stretch[filename])}
        items.append((page, records))
    if args.limit_pages:
        items = items[: args.limit_pages]

    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for rs in tqdm(ex.map(build_page, items, chunksize=4), total=len(items), desc="Pages") for r in rs]

    manifest = pd.DataFrame(rows).sort_values(["page_id", "read_order"], ignore_index=True)
    if manifest.custom_id.duplicated().any():
        raise SystemExit("custom_ids are not unique")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(args.output, index=False)
    print(f"{len(manifest):,} crops on {manifest.page_id.nunique():,} pages, {int(manifest.keep.sum()):,} kept -> {args.output}")
    print(f"labels: {manifest[manifest.keep].label.value_counts().to_dict()}")
    print(f"oversized: {int(manifest.is_oversized.sum()):,}, degenerate: {int(manifest.is_degenerate.sum()):,}")
    pieces = manifest[manifest.is_piece]
    split = len(pieces.drop_duplicates(["page_id", "source_region"]))
    print(f"split: {split:,} regions into {len(pieces):,} pieces, {int((~pieces.keep).sum()):,} too small to OCR")


if __name__ == "__main__":
    main()
