"""Work out how far each page's predicted regions are squeezed horizontally.

fakenewslib's predict_instances_argmax sends batches of 16 pages of different
sizes to the Mask2Former processor. The processor resizes each page and pads it to
the largest page in the batch, and post-processing then stretches the padded mask to
the page's own size without removing the padding. A page narrower than its
batch-mates therefore has its regions squeezed towards the left edge:

    x_true = x_predicted * x_stretch,    x_stretch = padded width / resized width

and likewise for y. Portrait pages all resize to the same height, so y only matters
for the two landscape pages. The GT benchmark pages are all one size, so nothing
was padded and that run is clean.

The stretch is computed from page sizes and file order alone. Resizing to a longest
side of 1536 and rounding widths up to a multiple of 64 were found by matching the
stretch measured from the page images, not read from a config. The checkpoint's
processor config is not available locally.

Writes data/production_240/page_registration.parquet.

Usage:
    uv run scripts/pipeline/build_registration_240.py
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PREDICTIONS = PROJECT_ROOT / "data" / "spiritualist_predictions" / "fakenewslib_results_all_spiritualist.jsonl"
OUT = PROJECT_ROOT / "data" / "production_240" / "page_registration.parquet"

BATCH_SIZE = 16
LONGEST_SIDE = 1536
SIZE_DIVISOR = 64


def main():
    frames: dict = {}
    with PREDICTIONS.open() as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                frames.setdefault(rec["filename"], (rec["image_width"], rec["image_height"]))

    # run_inference.py sorts the images, and the predictions keep that order.
    pages = pd.DataFrame([(f, w, h) for f, (w, h) in frames.items()], columns=["filename", "frame_w", "frame_h"])
    if not pages.filename.is_monotonic_increasing:
        raise SystemExit("predictions are not in sorted filename order, so batches cannot be recovered")

    pages["page_id"] = pages.filename.str.split(".").str[0]
    pages["batch"] = np.arange(len(pages)) // BATCH_SIZE
    scale = LONGEST_SIDE / pages[["frame_w", "frame_h"]].max(axis=1)
    for side in ("w", "h"):
        resized = (pages[f"frame_{side}"] * scale).astype(int)
        pages[f"resized_{side}"] = np.ceil(resized / SIZE_DIVISOR).astype(int) * SIZE_DIVISOR
        pages[f"padded_{side}"] = pages.groupby("batch")[f"resized_{side}"].transform("max")
    pages["x_stretch"] = pages.padded_w / pages.resized_w
    pages["y_stretch"] = pages.padded_h / pages.resized_h
    pages["affected"] = (pages.x_stretch > 1) | (pages.y_stretch > 1)

    pages.to_parquet(OUT, index=False)
    print(f"{int(pages.affected.sum()):,} of {len(pages):,} pages affected -> {OUT}")


if __name__ == "__main__":
    main()
