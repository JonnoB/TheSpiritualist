# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "pillow",
#     "pycocotools",
#     "pyarrow",
# ]
# ///

# Temporary: delete this notebook once the masking error is resolved.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import io
    import json
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    from PIL import Image
    from pycocotools import mask as mask_utils

    Image.MAX_IMAGE_PIXELS = None
    ROOT = Path(__file__).resolve().parent.parent
    DATA = ROOT / "data" / "production_240"

    estimates = json.loads((DATA / "cer_estimates.json").read_text())
    registration = pd.read_parquet(DATA / "page_registration.parquet")
    _keys = registration[["page_id", "x_stretch", "y_stretch", "affected"]]
    regions = pd.read_parquet(
        DATA / "final_dataset.parquet", columns=["custom_id", "page_id", "norm_chars", "disagreement"]
    ).merge(_keys, on="page_id")
    page_check = pd.read_parquet(DATA / "page_check.parquet").merge(_keys, on="page_id")
    mask_crops = pd.read_parquet(ROOT / "data" / "production_240_mask" / "manifest.parquet")
    mask_crops = mask_crops[mask_crops.keep].reset_index(drop=True)
    return (
        Image,
        ROOT,
        estimates,
        io,
        mask_crops,
        mask_utils,
        mo,
        np,
        page_check,
        pd,
        regions,
        registration,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # The masking error

    Inference batched pages of different sizes. The processor padded each batch to its
    largest page, and post-processing never removed that padding, so regions on a page
    smaller than its batch-mates were squeezed towards the top-left corner. Their box
    crops take in the neighbouring column and lose the ends of lines. The current
    dataset was OCR'd from those crops.

    The fix is built but not yet OCR'd: `scripts/pipeline/correct_masks_240.py` undoes the
    squeeze and re-runs column fill, and `scripts/pipeline/build_mask_crops_240.py` cuts
    mask-shaped crops. This notebook is temporary, and goes once that OCR is in.
    """)
    return


@app.cell
def _(mo, page_check, pd, regions, registration):
    def _pages(g):
        chars = g.gt_chars.sum()
        return pd.Series({
            "GT pages": len(g),
            "median page CER": g.cer.median(),
            "pooled page CER": (g.cer * g.gt_chars).sum() / chars,
            "median page SpACER": g.spacer.median(),
        })

    _check = page_check.groupby("affected").apply(_pages).round(4)
    _regions = regions.groupby("affected").agg(
        pages=("page_id", "nunique"),
        regions=("custom_id", "size"),
        characters=("norm_chars", "sum"),
        median_disagreement=("disagreement", "median"),
    ).round(4)
    _stretch = (
        registration[registration.affected]
        .assign(stretch=lambda d: d[["x_stretch", "y_stretch"]].max(axis=1).round(2))
        .groupby("stretch").size().rename("pages").reset_index()
    )
    mo.vstack([
        mo.md(
            "## Effect on the current dataset\n\n`affected` means the page's regions are squeezed. "
            "Page CER is a ceiling, because some order mismatch remains in it. 27 of the 49 GT "
            "pages are affected, against 22% of the corpus, so the GT pages overstate the corpus."
        ),
        mo.ui.table(_regions.reset_index(), selection=None, pagination=False),
        mo.ui.table(_check.reset_index(), selection=None, pagination=False),
        mo.md("Pages by stretch."),
        mo.ui.table(_stretch, selection=None, pagination=False),
    ])
    return


@app.cell
def _(estimates, mo, page_check):
    _m = estimates["mask_vs_box"]
    mo.vstack([
        mo.md(
            f"## Mask against box crops\n\nGreedy OCR on {_m['pages_without_loops']} GT pages with no "
            f"loops, page SpACER: mask median {_m['mask_median']:.4f}, box median {_m['box_median']:.4f}; "
            f"box worse on {_m['box_worse_on']}. The mask crops are from the GT scan at 300 DPI and the box "
            "crops from the production scan at 240 DPI, so this does not isolate crop shape."
        ),
        mo.ui.table(
            page_check.sort_values("cer", ascending=False)[
                ["gt_page", "page_id", "x_stretch", "spacer", "cer", "mask_greedy_spacer", "page_disagreement", "any_loop"]
            ].round(4),
            selection=None,
        ),
    ])
    return


@app.cell
def _(Image, ROOT, io, mask_crops, mask_utils, mo, np):
    def filled_over(r):
        """The original scan behind a crop, with everything the fill covered tinted red."""
        sx, sy = r.raw_w / r.page_w, r.raw_h / r.page_h
        with Image.open(ROOT / r.raw_path) as page:
            box = (r.crop_x * sx, r.crop_y * sy, (r.crop_x + r.crop_w) * sx, (r.crop_y + r.crop_h) * sy)
            scan = page.convert("L").crop(tuple(round(v) for v in box)).resize((r.crop_w, r.crop_h), Image.LANCZOS)
        mask = mask_utils.decode({"size": [r.rle_h, r.rle_w], "counts": r.rle_counts.encode()}).astype(bool)
        rows = ((r.crop_y + np.arange(r.crop_h) + 0.5) * r.rle_h / r.page_h).astype(int).clip(0, r.rle_h - 1)
        cols = ((r.crop_x + np.arange(r.crop_w) + 0.5) * r.rle_w / r.page_w).astype(int).clip(0, r.rle_w - 1)
        inside = mask[np.ix_(rows, cols)]
        rgb = np.repeat(np.asarray(scan)[:, :, None], 3, axis=2).astype(float)
        rgb[~inside] = 0.6 * rgb[~inside] + 0.4 * np.array([230, 40, 40])
        return Image.fromarray(rgb.astype(np.uint8))

    def png(image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)
        return buffer

    crop_seed = mo.ui.number(value=0, label="seed")
    crop_size = mo.ui.number(value=200, start=10, stop=5000, step=10, label="sample size")
    crop_labels = mo.ui.multiselect(
        sorted(mask_crops.label.unique()), value=["text", "list"], label="labels"
    )
    crop_pages = mo.ui.dropdown(["all pages", "mis-registered", "registered"], value="all pages", label="pages")
    crop_fill = mo.ui.dropdown(
        ["any", "column fill: extended", "column fill: new region", "no column fill"],
        value="any",
        label="column fill",
    )
    mo.vstack([
        mo.md(
            "## Corrected mask crops\n\nThese are waiting for OCR, so there is no text to show. "
            "Left is what OCR will receive. Right is the original scan, with everything the "
            "paper-tone fill covered tinted red, so red over print is text removed from this "
            "region. Print clipped at a region's top or bottom is what to look for. A crop's "
            "column fill status says whether fakenewslib extended the region, or made it, to "
            "close a gap in the column."
        ),
        mo.hstack([crop_seed, crop_size]),
        mo.hstack([crop_labels, crop_pages, crop_fill]),
    ])
    return crop_fill, crop_labels, crop_pages, crop_seed, crop_size, filled_over, png


@app.cell
def _(crop_fill, crop_labels, crop_pages, crop_seed, crop_size, mask_crops, mo):
    _kept = mask_crops[mask_crops.label.isin(crop_labels.value)]
    if crop_pages.value != "all pages":
        _squeezed = (_kept.x_stretch > 1) | (_kept.y_stretch > 1)
        _kept = _kept[_squeezed == (crop_pages.value == "mis-registered")]
    if crop_fill.value == "column fill: extended":
        _kept = _kept[_kept.column_fill == "extended"]
    elif crop_fill.value == "column fill: new region":
        _kept = _kept[_kept.column_fill == "new"]
    elif crop_fill.value == "no column fill":
        _kept = _kept[_kept.column_fill.isna()]
    crop_sample = _kept.sample(min(len(_kept), int(crop_size.value)), random_state=int(crop_seed.value))
    crop_page = mo.ui.number(value=1, start=1, stop=max(1, -(-len(crop_sample) // 10)), label="page of 10")
    mo.vstack([mo.md(f"{len(_kept):,} crops match, {len(crop_sample):,} sampled."), crop_page])
    return crop_page, crop_sample


@app.cell
def _(ROOT, crop_page, crop_sample, filled_over, mo, png):
    _start = (int(crop_page.value) - 1) * 10
    _cards = [
        mo.vstack([
            mo.md(
                f"**{_r.custom_id}** · {_r.label} · stretch {max(_r.x_stretch, _r.y_stretch):.2f} · "
                f"mask fill {_r.mask_fill:.2f} · "
                f"column fill: {_r.column_fill if isinstance(_r.column_fill, str) else 'none'}"
            ),
            mo.hstack(
                [mo.image(src=str(ROOT / _r.crop_path)), mo.image(src=png(filled_over(_r)))],
                justify="start",
                align="start",
            ),
        ])
        for _r in crop_sample.iloc[_start : _start + 10].itertuples()
    ]
    mo.vstack(_cards, gap=1.5) if _cards else mo.md("Nothing to show.")
    return


if __name__ == "__main__":
    app.run()
