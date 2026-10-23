# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "pillow",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from pathlib import Path
    from PIL import Image, ImageDraw

    return Image, ImageDraw, Path, mo, pd


@app.cell
def _(mo):
    mo.md(
        """
        # Masthead box editor

        The masthead SSU box on ~6 pages (the first page of each issue) clips
        the decorative title's ascenders, even against the correct source
        image (`data/spiritualist_images_original`). Edit the table below
        (x, y, width, height, in the native 2479-wide GT frame) and use the
        preview to check your edit before saving.

        Only pages you actually need to touch require editing — unedited
        rows are written through unchanged, so it's safe to export at any
        point.
        """
    )
    return


@app.cell
def _(Path):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    BBOX_CSV = PROJECT_ROOT / "data" / "spiritualist_gt_ssu_bboxes.csv"
    IMAGE_DIR = PROJECT_ROOT / "data" / "spiritualist_images_original"
    OUTPUT_CSV = PROJECT_ROOT / "data" / "masthead_boxes_corrected.csv"
    return BBOX_CSV, IMAGE_DIR, OUTPUT_CSV, PROJECT_ROOT


@app.cell
def _(BBOX_CSV, pd):
    gt = pd.read_csv(BBOX_CSV)
    masthead_df = (
        gt[gt.ssu_id.str.contains("masthead")][["page_id", "ssu_id", "x", "y", "width", "height"]]
        .sort_values("page_id")
        .reset_index(drop=True)
    )
    return (masthead_df,)


@app.cell
def _(masthead_df, mo):
    editor = mo.ui.data_editor(masthead_df, label="masthead boxes (native 2479-frame px)")
    editor
    return (editor,)


@app.cell
def _(editor, mo, pd):
    edited_df = pd.DataFrame(editor.value)
    page_dropdown = mo.ui.dropdown(
        options=sorted(edited_df["page_id"].unique()),
        value=sorted(edited_df["page_id"].unique())[0],
        label="preview page_id",
    )
    context_slider = mo.ui.slider(start=0, stop=400, step=25, value=100, label="context margin (px)")
    mo.hstack([page_dropdown, context_slider])
    return context_slider, edited_df, page_dropdown


@app.cell
def _(IMAGE_DIR, Image, ImageDraw, context_slider, edited_df, mo, page_dropdown):
    row = edited_df[edited_df.page_id == page_dropdown.value].iloc[0]
    img = Image.open(IMAGE_DIR / f"{page_dropdown.value}.jpg").convert("RGB")
    img_w, img_h = img.size

    x0, y0 = float(row.x), float(row.y)
    x1, y1 = x0 + float(row.width), y0 + float(row.height)

    ctx = context_slider.value
    crop_x0 = max(0, x0 - ctx)
    crop_y0 = max(0, y0 - ctx)
    crop_x1 = min(img_w, x1 + ctx)
    crop_y1 = min(img_h, y1 + ctx)

    view = img.crop((round(crop_x0), round(crop_y0), round(crop_x1), round(crop_y1)))
    draw = ImageDraw.Draw(view)
    draw.rectangle(
        (x0 - crop_x0, y0 - crop_y0, x1 - crop_x0, y1 - crop_y0), outline="lime", width=3
    )

    caption = mo.md(f"**{row.page_id}**: x={row.x} y={row.y} width={row.width} height={row.height}")
    mo.vstack([caption, mo.image(view)])
    return


@app.cell
def _(mo):
    export_button = mo.ui.button(label="Write data/masthead_boxes_corrected.csv", value=0, on_click=lambda v: v + 1)
    export_button
    return (export_button,)


@app.cell
def _(OUTPUT_CSV, editor, export_button, mo, pd):
    if export_button.value > 0:
        pd.DataFrame(editor.value).to_csv(OUTPUT_CSV, index=False)
        result = mo.md(f"Saved {len(editor.value)} rows to `{OUTPUT_CSV}`")
    else:
        result = mo.md("*(click the button above to save)*")
    result
    return


if __name__ == "__main__":
    app.run()
