# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "pyarrow",
#     "numpy",
#     "matplotlib",
#     "Pillow",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    # The segmentation is imported from the build script, not reimplemented,
    # so what is checked here is exactly what gets cut.
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "experiments" / "dpi"))
    from build_gt_paragraphs import INDENT, SHORT, merge_rows, paragraph_starts, segment

    return (
        INDENT,
        Image,
        PROJECT_ROOT,
        SHORT,
        merge_rows,
        mo,
        np,
        pd,
        paragraph_starts,
        plt,
        segment,
    )


@app.cell
def _(INDENT, SHORT, mo):
    mo.md(rf"""
    # Ground-truth paragraph crops: checking the split

    The DPI and sampling experiments need crops shaped like the ones the
    production parser cuts, but with exact reference text and no parsing error.
    `build_gt_paragraphs.py` splits each ground-truth region into paragraphs from
    its line boxes: a paragraph starts after a **short** row (ending more than
    {SHORT:g} line-heights before the right margin) that is followed by an
    **indented** row (starting more than {INDENT:g} line-heights after the left
    margin). Rule `short` drops the indent requirement. `max rows` optionally
    splits very long paragraphs into near-equal pieces at line boundaries.
    `merge orphans` folds single-row paragraphs into a neighbour: an SSU's first
    paragraph merges down (headings, tails continued from the previous column),
    any other merges up, and a row still alone joins a paragraph of another SSU
    directly above or below it in the same column if that adds no other text.

    This notebook checks the split three ways: size against the parser's regions,
    by eye on the page, and on the rows where the two rules disagree.
    """)
    return


@app.cell
def _(PROJECT_ROOT, pd):
    lines = pd.read_csv(PROJECT_ROOT / "data" / "gt_line_boxes.csv")
    # Hand-corrected front-page masthead boxes; the build script applies them too.
    overrides = pd.read_csv(PROJECT_ROOT / "data" / "masthead_boxes_corrected.csv")
    _bench = pd.read_parquet(PROJECT_ROOT / "data" / "benchmark_spacer" / "pred_regions.parquet")
    _prod = pd.read_parquet(PROJECT_ROOT / "data" / "production" / "manifest.parquet", columns=["long_side", "keep"])
    parser_sizes = {
        "parser, benchmark pages": _bench.long_side[_bench.keep & ~_bench.is_degenerate],
        "parser, production": _prod.long_side[_prod.keep],
    }
    return lines, overrides, parser_sizes


@app.cell
def _(mo):
    rule = mo.ui.radio(["both", "short"], value="both", label="paragraph-start rule", inline=True)
    max_rows = mo.ui.dropdown(["none", "30", "40", "60", "80"], value="none", label="max rows per paragraph")
    merge = mo.ui.checkbox(value=True, label="merge orphans")
    mo.hstack([rule, max_rows, merge], justify="start", gap=2)
    return max_rows, merge, rule


@app.cell
def _(lines, max_rows, merge, overrides, rule, segment):
    paras = segment(
        lines, rule.value, None if max_rows.value == "none" else int(max_rows.value), merge.value, overrides
    )
    paras["kind"] = paras.ssu_id.str.extract(r"_(col|span)_")[0]
    return (paras,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Size against the parser

    Long edge at 300 DPI, and the share over each model's input limit
    (1,288 px for olmOCR and DeepSeek, 1,540 px for LightOn). The target is the
    production row: the benchmark should exceed the limits about as often as the
    crops it stands in for. Every setting is shown so the choice is visible.
    """)
    return


@app.cell
def _(lines, overrides, parser_sizes, pd, segment):
    def size_row(name, s, n_regions=None):
        return {
            "crops": name,
            "regions": n_regions if n_regions is not None else len(s),
            "median long edge": int(s.median()),
            "p90": int(s.quantile(0.9)),
            "max": int(s.max()),
            "% over 1288": round(100 * (s > 1288).mean(), 1),
            "% over 1540": round(100 * (s > 1540).mean(), 1),
        }

    _rows = [size_row(k, v) for k, v in parser_sizes.items()]
    for _rule in ("both", "short"):
        for _merge in (True, False):
            for _mr in (None, 60):
                _p = segment(lines, _rule, _mr, _merge, overrides)
                _rows.append(
                    size_row(
                        f"GT paragraphs: {_rule}, {'merged' if _merge else 'orphans kept'}, max rows {_mr or 'none'}",
                        _p.long_side,
                    )
                    | {"single-row %": round(100 * (_p.n_rows == 1).mean(), 1)}
                )
    pd.DataFrame(_rows)
    return


@app.cell
def _(paras, pd):
    # Where the over-limit crops come from under the current setting: column
    # paragraphs exceed by height (no typographic break), spanning headings by
    # width.
    pd.DataFrame(
        {
            "paragraphs": paras.groupby("kind").size(),
            "% over 1288": paras.groupby("kind").long_side.apply(lambda s: round(100 * (s > 1288).mean(), 1)),
            "% over 1288 by width": paras.assign(w=paras.x1 - paras.x0)
            .groupby("kind")
            .w.apply(lambda s: round(100 * (s > 1288).mean(), 1)),
        }
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. On the page

    Each crop as cut, alternating colours within a region. Red ticks on the left
    margin mark rows where the `short` rule starts a paragraph and `both` does
    not: those are the breaks to judge by eye.
    """)
    return


@app.cell
def _(lines, mo):
    page = mo.ui.dropdown(sorted(lines.page_id.unique()), value=sorted(lines.page_id.unique())[0], label="page")
    page
    return (page,)


@app.cell
def _(merge_rows, np, paragraph_starts, pd, lines):
    # Rows where the two rules disagree, for every page: the short line ends a
    # paragraph under `short` but the next row is not indented, so `both` keeps
    # going.
    _rows = []
    for (_pg, _ssu), _g in lines.groupby(["page_id", "ssu_id"], sort=False):
        _r = merge_rows(_g)
        _diff = paragraph_starts(_r, "short") & ~paragraph_starts(_r, "both")
        for _i in np.where(_diff)[0]:
            _rows.append(
                {
                    "page_id": _pg,
                    "ssu_id": _ssu,
                    "y": int(_r.y.iloc[_i]),
                    "x": int(_r.x.iloc[_i]),
                    "short row": _r.text.iloc[_i - 1],
                    "next row (not indented)": _r.text.iloc[_i],
                }
            )
    disagree = pd.DataFrame(_rows)
    return (disagree,)


@app.cell
def _(Image, PROJECT_ROOT, disagree, page, paras, plt):
    _p = paras[paras.page_id == page.value]
    _img = Image.open(PROJECT_ROOT / "data" / "spiritualist_images_original" / _p.filename.iloc[0])
    _fig, _ax = plt.subplots(figsize=(7, 7 * _img.height / _img.width))
    _ax.imshow(_img, cmap="gray")
    _colours = ["#2a78d6", "#eb6834"]
    for _r in _p.itertuples():
        _ax.add_patch(
            plt.Rectangle(
                (_r.x0, _r.y0), _r.x1 - _r.x0, _r.y1 - _r.y0,
                fill=False, lw=1.2, edgecolor=_colours[_r.para % 2],
            )
        )
    _d = disagree[disagree.page_id == page.value]
    _ax.scatter(_d.x - 25, _d.y + 10, marker=">", s=40, color="#d03b3b", zorder=3)
    _ax.set_axis_off()
    _ax.set_title(f"{page.value}: {len(_p)} crops, {len(_d)} rule disagreements", loc="left", fontsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Where the rules disagree

    Every short row whose next row is not indented, across all pages. If most
    of these are genuine paragraph ends (a heading's last line, the end of a
    list item, a paragraph set without indent), use `short`; if most are short
    lines inside a running paragraph, keep `both`.
    """)
    return


@app.cell
def _(disagree, mo):
    mo.vstack(
        [
            mo.md(f"**{len(disagree)} rows** start a paragraph under `short` but not under `both`."),
            mo.ui.table(disagree, selection=None, page_size=15),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. The longest paragraphs

    Paragraphs with the most rows under the current setting. With no row cap
    these include whole columns set as one paragraph with no break, which no
    typographic rule can split; pick one to see its crop.
    """)
    return


@app.cell
def _(mo, paras):
    _long = paras.nlargest(15, "n_rows")
    longest = mo.ui.table(
        _long[["page_id", "ssu_id", "para", "n_rows", "long_side"]].reset_index(drop=True),
        selection="single",
        page_size=15,
    )
    longest
    return (longest,)


@app.cell
def _(Image, PROJECT_ROOT, longest, mo, paras, plt):
    _sel = longest.value
    if len(_sel) == 0:
        _out = mo.md("_Select a row above to see its crop._")
    else:
        _s = _sel.iloc[0]
        _r = paras[(paras.page_id == _s.page_id) & (paras.ssu_id == _s.ssu_id) & (paras.para == _s.para)].iloc[0]
        _crop = Image.open(PROJECT_ROOT / "data" / "spiritualist_images_original" / _r.filename).crop(
            (_r.x0, _r.y0, _r.x1, _r.y1)
        )
        _fig, _ax = plt.subplots(figsize=(3.5, 3.5 * _crop.height / _crop.width))
        _ax.imshow(_crop, cmap="gray")
        _ax.set_axis_off()
        _out = mo.hstack([_fig, mo.md(f"```\n{_r.gt_text[:1500]}\n```")], widths=[1, 2])
    _out
    return


@app.cell
def _(mo, paras):
    _single = paras[paras.n_rows == 1]
    mo.vstack(
        [
            mo.md(
                f"""
    ## 4b. Single-row paragraphs left

    **{len(_single)} of {len(paras)}** paragraphs are one row under the current
    setting, and **{(paras.absorbed_ssus != "").sum()}** crops absorbed a one-row
    neighbour from another SSU. Rows left alone had no neighbour that could take
    them without widening a crop or adding another paragraph's text: mostly
    running heads, dates and isolated notes.
    """
            ),
            mo.ui.table(_single[["page_id", "ssu_id", "gt_text", "long_side"]], selection=None, page_size=10),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Containment: is each crop's text only its own?

    For "pure OCR error", a crop must hold its own lines and no one else's.
    The ALTO line boxes are taller than the line spacing (about 32 px boxes at
    a 25 px pitch at 300 DPI), so consecutive boxes always overlap and a
    box-area test would flag every line. The test therefore uses each line's
    *core*, the middle 60% of its box height where the letters sit. Foreign
    lines partly inside are slivers of the neighbouring line's ascenders and
    descenders where the crop was cut through an overlap; foreign lines more
    than half inside are text the reference does not contain.
    """)
    return


@app.cell
def _(lines, np, paras, pd):
    _core = lines.assign(
        y=lines.y + 0.2 * lines.height,
        b=lines.y + 0.8 * lines.height,
        r=lines.x + lines.width,
        h=0.6 * lines.height,
    )

    def _inside(o, c):
        iw = (np.minimum(o.r, c.x1) - np.maximum(o.x, c.x0)).clip(lower=0)
        ih = (np.minimum(o.b, c.y1) - np.maximum(o.y, c.y0)).clip(lower=0)
        return iw * ih / (o.width * o.h)

    _foreign, _own, _rows = [], [], []
    for _pg, _g in paras.groupby("page_id"):
        _ln = _core[_core.page_id == _pg]
        for _c in _g.itertuples():
            _f = _inside(_ln.drop(_c.line_ids), _c)
            _o = _inside(_ln.loc[_c.line_ids], _c)
            _foreign += list(_f[_f > 0])
            _own += list(_o)
            if (_f > 0.5).any():
                _rows.append({"page_id": _pg, "ssu_id": _c.ssu_id, "para": _c.para, "foreign lines": int((_f > 0.5).sum())})
    _foreign, _own = np.array(_foreign), np.array(_own)
    containment = pd.DataFrame(
        [
            {"check": "foreign lines > 50% inside a crop", "count": int((_foreign > 0.5).sum())},
            {"check": "foreign lines 10-50% inside (slivers)", "count": int(((_foreign > 0.1) & (_foreign <= 0.5)).sum())},
            {"check": "own lines >= 90% inside", "count": f"{(_own >= 0.9).mean():.1%} of {len(_own)}"},
            {"check": "own lines < 75% inside", "count": int((_own < 0.75).sum())},
        ]
    )
    contaminated = pd.DataFrame(_rows)
    containment
    return (contaminated,)


@app.cell
def _(contaminated, mo):
    mo.vstack(
        [
            mo.md(f"**{len(contaminated)} crops** hold more than half of some foreign line: candidates to drop or inspect."),
            mo.ui.table(contaminated, selection=None, page_size=10),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
