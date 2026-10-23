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
    import xml.etree.ElementTree as ET

    return ET, Image, ImageDraw, Path, mo, pd


@app.cell
def _(mo):
    mo.md("""
    # GT region box inspector

    Overlays word-level boxes (red, from the raw ALTO `<String>` elements),
    line-level boxes (blue, the recomputed envelope in `gt_line_boxes.csv`),
    the SSU envelope (green, `gt_ssu_from_lines.csv`), and an adjustable
    padded envelope (orange) on top of the native-resolution raw page, so
    you can see how much padding is needed to stop clipping real text.
    """)
    return


@app.cell
def _(Path):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    LINE_CSV = PROJECT_ROOT / "data" / "gt_line_boxes.csv"
    SSU_CSV = PROJECT_ROOT / "data" / "gt_ssu_from_lines.csv"
    XML_DIR = PROJECT_ROOT / "data" / "ocr_gt_with_ssu"
    RAW_DIR = PROJECT_ROOT / "data" / "gt_raw_pages"
    return LINE_CSV, RAW_DIR, SSU_CSV, XML_DIR


@app.cell
def _(LINE_CSV, SSU_CSV, pd):
    line_df = pd.read_csv(LINE_CSV)
    ssu_df = pd.read_csv(SSU_CSV)
    return line_df, ssu_df


@app.cell
def _(RAW_DIR, mo, ssu_df):
    available_pages = sorted(
        p for p in ssu_df["page_id"].unique() if (RAW_DIR / f"{p}.jpg").exists()
    )
    default_page = "0010_p010" if "0010_p010" in available_pages else available_pages[0]
    page_dropdown = mo.ui.dropdown(options=available_pages, value=default_page, label="page_id")
    page_dropdown
    return (page_dropdown,)


@app.cell
def _(mo, page_dropdown, ssu_df):
    page_ssus = sorted(ssu_df.loc[ssu_df.page_id == page_dropdown.value, "ssu_id"].unique())
    default_ssu = "ssu_3_col_1" if "ssu_3_col_1" in page_ssus else (page_ssus[0] if page_ssus else None)
    ssu_dropdown = mo.ui.dropdown(options=page_ssus, value=default_ssu, label="ssu_id")
    ssu_dropdown
    return (ssu_dropdown,)


@app.cell
def _(mo):
    padding_slider = mo.ui.slider(start=0, stop=250, step=5, value=0, label="padding (native px)")
    context_slider = mo.ui.slider(start=0, stop=500, step=25, value=150, label="context margin (native px)")
    show_words = mo.ui.checkbox(value=True, label="word boxes")
    show_lines = mo.ui.checkbox(value=True, label="line boxes")
    show_ssu = mo.ui.checkbox(value=True, label="ssu envelope")
    show_padded = mo.ui.checkbox(value=True, label="padded envelope")
    mo.hstack([padding_slider, context_slider, show_words, show_lines, show_ssu, show_padded])
    return (
        context_slider,
        padding_slider,
        show_lines,
        show_padded,
        show_ssu,
        show_words,
    )


@app.cell
def _(ET, XML_DIR, page_dropdown):
    ALTO_NS = {"alto": "http://www.loc.gov/standards/alto/ns-v4#"}

    def load_word_boxes(page_id):
        xml_path = XML_DIR / f"{page_id}.xml"
        tree = ET.parse(xml_path)
        root = tree.getroot()
        rows = []
        for line in root.findall(".//alto:TextLine", ALTO_NS):
            ssu_id = line.attrib.get("SSU", "").strip()
            if not ssu_id:
                continue
            for s in line:
                if s.tag.split("}")[-1] != "String":
                    continue
                rows.append(
                    {
                        "ssu_id": ssu_id,
                        "x": int(s.attrib.get("HPOS", 0)),
                        "y": int(s.attrib.get("VPOS", 0)),
                        "width": int(s.attrib.get("WIDTH", 0)),
                        "height": int(s.attrib.get("HEIGHT", 0)),
                        "content": s.attrib.get("CONTENT", ""),
                    }
                )
        return rows

    word_boxes = load_word_boxes(page_dropdown.value)
    return (word_boxes,)


@app.cell
def _(page_dropdown, ssu_df, ssu_dropdown):
    ssu_row = ssu_df[
        (ssu_df.page_id == page_dropdown.value) & (ssu_df.ssu_id == ssu_dropdown.value)
    ].iloc[0]
    return (ssu_row,)


@app.cell
def _(
    Image,
    ImageDraw,
    RAW_DIR,
    context_slider,
    line_df,
    mo,
    padding_slider,
    page_dropdown,
    show_lines,
    show_padded,
    show_ssu,
    show_words,
    ssu_row,
    word_boxes,
):
    raw = Image.open(RAW_DIR / f"{page_dropdown.value}.jpg")
    raw_w, raw_h = raw.size
    sx = raw_w / ssu_row.image_width
    sy = raw_h / ssu_row.image_height

    def to_native(x, y, w, h):
        return (x * sx, y * sy, (x + w) * sx, (y + h) * sy)

    ssu_x0, ssu_y0, ssu_x1, ssu_y1 = to_native(ssu_row.x, ssu_row.y, ssu_row.width, ssu_row.height)

    ctx = context_slider.value
    crop_x0 = max(0, ssu_x0 - ctx)
    crop_y0 = max(0, ssu_y0 - ctx)
    crop_x1 = min(raw_w, ssu_x1 + ctx)
    crop_y1 = min(raw_h, ssu_y1 + ctx)

    view = raw.crop((round(crop_x0), round(crop_y0), round(crop_x1), round(crop_y1))).convert("RGB")
    draw = ImageDraw.Draw(view)

    def offset(box):
        x0, y0, x1, y1 = box
        return (x0 - crop_x0, y0 - crop_y0, x1 - crop_x0, y1 - crop_y0)

    if show_words.value:
        for wb in word_boxes:
            if wb["ssu_id"] != ssu_row.ssu_id:
                continue
            box = to_native(wb["x"], wb["y"], wb["width"], wb["height"])
            draw.rectangle(offset(box), outline="red", width=2)

    if show_lines.value:
        page_lines = line_df[(line_df.page_id == ssu_row.page_id) & (line_df.ssu_id == ssu_row.ssu_id)]
        for r in page_lines.itertuples():
            box = to_native(r.x, r.y, r.width, r.height)
            draw.rectangle(offset(box), outline="blue", width=2)

    if show_ssu.value:
        draw.rectangle(offset((ssu_x0, ssu_y0, ssu_x1, ssu_y1)), outline="lime", width=3)

    if show_padded.value and padding_slider.value > 0:
        p = padding_slider.value
        draw.rectangle(
            offset((ssu_x0 - p, ssu_y0 - p, ssu_x1 + p, ssu_y1 + p)),
            outline="orange",
            width=3,
        )

    caption = mo.md(
        f"**{ssu_row.page_id} / {ssu_row.ssu_id}**  \n"
        f"padding = {padding_slider.value}px native "
        f"(~{padding_slider.value / sx:.0f}px in the {ssu_row.image_width}-wide GT frame)  \n"
        f"gt_text: {ssu_row.gt_text[:200]}"
    )

    mo.vstack([caption, mo.image(view)])
    return


if __name__ == "__main__":
    app.run()
