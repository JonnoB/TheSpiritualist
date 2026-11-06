# Runs in the project venv, like benchmark_spacer.py:
#
#     marimo edit notebooks/mote_mask2former.py

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MOTe for the Mask2Former parser on the GT pages

    The 49 ground-truth pages with SSU annotations are held out of training, so
    this is where the parser's layout errors can be seen directly, not just
    through the SpACER `d_pars` number in `benchmark_spacer.py`.

    Each pixel inside a GT region is one of:
    **covered** (green, one prediction, from the right SSU),
    **overlap** (amber, two or more predictions),
    **trespass** (red, a prediction that belongs to a different SSU spills in),
    **overlap + trespass** (purple), or
    **missing** (grey, no prediction).
    Predicted pixels outside every GT region are **excess** (blue). Excess is
    shown but is not part of the MOTe sum.

    **Predictions** are the raw model masks from
    `spiritualist_benchmark_predictions.jsonl`: undilated and before any
    pipeline filtering, so this scores the model, not the crops. All are in the
    992×1403 inference frame, which the GT and the page image are scaled to.
    **Column-filled** is the same predictions after gap filling in the body
    columns (`*_filled.jsonl`, written by fakenewslib's `fill_columns.py`).

    **GT geometry.** The SSU annotations have both a box and a polygon traced
    around the lines. Boxes are what the SpACER parsing-model comparison uses,
    but against a mask parser they count every blank strip between paragraphs
    in a column as missing. Polygons follow the text, so the default is
    polygons. Front-page mastheads in `masthead_boxes_corrected.csv` replace
    the annotated ones, which on those pages cover only the strip under the
    title.
    """)
    return


@app.cell
def _():
    import json
    from functools import cache
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageDraw
    from pycocotools import mask as mask_utils

    from mote_error import mote
    from mote_error.adapters import boxes_to_gt_ssu_map
    from mote_error.types import MaskInstance
    from mote_error.visualisation import (
        MOTE_COLORS,
        class_palette,
        compute_class_masks,
        compute_mote_masks,
        visualize_class_masks,
        visualize_mote_states,
    )

    return (
        Image,
        ImageDraw,
        MOTE_COLORS,
        MaskInstance,
        Path,
        boxes_to_gt_ssu_map,
        cache,
        class_palette,
        compute_class_masks,
        compute_mote_masks,
        json,
        mask_utils,
        mo,
        mote,
        np,
        pd,
        plt,
        visualize_class_masks,
        visualize_mote_states,
    )


@app.cell
def _(Path, mo):
    ROOT = Path(__file__).resolve().parent.parent

    # The column-filled file is written by fakenewslib's scripts/fill_columns.py.
    _files = {
        "raw": ROOT / "data/spiritualist_benchmark_predictions.jsonl",
        "column-filled": ROOT / "data/spiritualist_benchmark_predictions_filled.jsonl",
    }
    _files = {k: v for k, v in _files.items() if v.exists()}
    predictions_picker = mo.ui.radio(options=_files, value="raw", label="Predictions")
    predictions_picker
    return ROOT, predictions_picker


@app.cell
def _(ROOT, json, pd, predictions_picker):
    PREDICTIONS_PATH = predictions_picker.value
    GT_BBOX_PATH = ROOT / "data/spiritualist_gt_ssu_bboxes.csv"
    MASTHEAD_PATH = ROOT / "data/masthead_boxes_corrected.csv"
    DECOMP_PATH = ROOT / "data/benchmark_spacer/decomposition.parquet"
    IMAGE_DIR = ROOT / "data/spiritualist_images_original"

    # Model frame. Every prediction RLE has this size.
    FRAME_W, FRAME_H = 992, 1403

    gt_df = pd.read_csv(GT_BBOX_PATH)
    # mote_error wants positive int SSU ids, unique within a page.
    gt_df["ssu_int"] = gt_df.groupby("page_id")["ssu_id"].transform(
        lambda s: pd.factorize(s)[0] + 1
    )
    _mast = pd.read_csv(MASTHEAD_PATH).set_index(["page_id", "ssu_id"])
    gt_df["corrected"] = False
    for (_page, _ssu), _row in _mast.iterrows():
        _i = (gt_df.page_id == _page) & (gt_df.ssu_id == _ssu)
        gt_df.loc[_i, ["x", "y", "width", "height"]] = _row[["x", "y", "width", "height"]].values
        gt_df.loc[_i, "corrected"] = True

    pred_df = pd.DataFrame(
        json.loads(_l) for _l in PREDICTIONS_PATH.open() if _l.strip()
    )
    pred_df["page_id"] = pred_df["filename"].str.rsplit(".", n=1).str[0]
    pred_df["pred_id"] = pred_df.groupby("page_id").cumcount()
    assert (pred_df.image_width == FRAME_W).all() and (pred_df.image_height == FRAME_H).all()

    pages = sorted(set(gt_df.page_id) & set(pred_df.page_id))
    pred_classes = sorted(pred_df["class"].unique())
    print(f"{len(pages)} pages, {len(pred_df[pred_df.page_id.isin(pages)])} predictions")
    return (
        DECOMP_PATH,
        FRAME_H,
        FRAME_W,
        IMAGE_DIR,
        gt_df,
        pages,
        pred_classes,
        pred_df,
    )


@app.cell
def _(mo, pred_classes):
    geometry_picker = mo.ui.radio(
        options=["polygon", "box"], value="polygon", label="GT geometry"
    )
    # Tables were never transcribed, so the GT has no table regions and every
    # table prediction is excess. benchmark_spacer.py drops them too.
    exclude_picker = mo.ui.multiselect(
        options=pred_classes, value=["table"], label="Drop predicted classes"
    )
    mo.hstack([geometry_picker, exclude_picker], justify="start", gap=2)
    return exclude_picker, geometry_picker


@app.cell
def _(
    FRAME_H,
    FRAME_W,
    IMAGE_DIR,
    Image,
    ImageDraw,
    MaskInstance,
    boxes_to_gt_ssu_map,
    cache,
    gt_df,
    mask_utils,
    np,
    pred_df,
):
    def gt_map(page, geometry):
        """SSU id map in the model frame.

        Polygons are painted in annotation order, so where two overlap the
        later one wins; boxes use mote_error's first-write-wins. Corrected
        mastheads are always boxes, since the correction is a box.
        """
        rows = gt_df[gt_df.page_id == page]
        page_w, page_h = int(rows.image_width.iloc[0]), int(rows.image_height.iloc[0])
        if geometry == "box":
            return boxes_to_gt_ssu_map(
                rows.to_dict("records"), page_w, page_h, FRAME_W, FRAME_H, ssu_id_key="ssu_int"
            )
        sx, sy = FRAME_W / page_w, FRAME_H / page_h
        canvas = Image.new("I", (FRAME_W, FRAME_H), 0)
        draw = ImageDraw.Draw(canvas)
        for r in rows.itertuples():
            if r.corrected:
                draw.rectangle(
                    [r.x * sx, r.y * sy, (r.x + r.width) * sx, (r.y + r.height) * sy],
                    fill=int(r.ssu_int),
                )
                continue
            pts = [tuple(map(float, p.split(","))) for p in r.polygon_points.split()]
            draw.polygon([(x * sx, y * sy) for x, y in pts], fill=int(r.ssu_int))
        return np.array(canvas, dtype=np.int32)

    @cache
    def page_preds(page, exclude):
        rows = pred_df[(pred_df.page_id == page) & ~pred_df["class"].isin(exclude)]
        return [
            MaskInstance(
                mask=mask_utils.decode(
                    {"size": r.rle["size"], "counts": r.rle["counts"].encode()}
                ).astype(bool),
                label=r["class"],
                pred_id=int(r.pred_id),
            )
            for _, r in rows.iterrows()
        ]

    @cache
    def page_image(page):
        img = Image.open(IMAGE_DIR / f"{page}.jpg").convert("L")
        return np.array(img.resize((FRAME_W, FRAME_H), Image.Resampling.LANCZOS))

    return gt_map, page_image, page_preds


@app.cell
def _(
    DECOMP_PATH,
    compute_mote_masks,
    exclude_picker,
    geometry_picker,
    gt_map,
    mo,
    mote,
    np,
    page_preds,
    pages,
    pd,
):
    """Score every page, and attribute excess and trespass pixels to the
    predicted class that caused them."""
    _geometry = geometry_picker.value
    _exclude = tuple(sorted(exclude_picker.value))
    STATES = ["covered", "overlap", "trespass", "overlap_trespass", "missing", "excess"]

    _rows, _px_rows, _class_rows = [], [], []
    for _page in mo.status.progress_bar(pages, title="Scoring pages"):
        _gt = gt_map(_page, _geometry)
        _preds = page_preds(_page, _exclude)
        _res = mote(_gt, _preds)
        _masks = compute_mote_masks(_gt, _preds)
        _rows.append({"page": _page, "n_gt": len(np.unique(_gt)) - 1, "n_pred": len(_preds), **_res._asdict()})
        _px_rows.append({"page": _page, **{s: int(_masks[s].sum()) for s in STATES}})
        _bad_in = _masks["trespass"] | _masks["overlap_trespass"]
        for _p in _preds:
            _class_rows.append({
                "class": _p.label,
                "px": int(_p.mask.sum()),
                "excess_px": int((_p.mask & (_gt == 0)).sum()),
                "in_trespass_px": int((_p.mask & (_bad_in > 0)).sum()),
            })

    page_scores = pd.DataFrame(_rows)
    _decomp = pd.read_parquet(DECOMP_PATH)
    _decomp = _decomp[(_decomp.normalisation == "verbatim") & (_decomp.ocr_pass == "cold")]
    page_scores = page_scores.merge(
        _decomp[["page", "d_pars_macro"]].rename(columns={"d_pars_macro": "spacer_d_pars"}),
        on="page",
        how="left",
    ).sort_values("mote", ascending=False, ignore_index=True)

    pixel_totals = pd.DataFrame(_px_rows).set_index("page")
    class_errors = (
        pd.DataFrame(_class_rows)
        .groupby("class")
        .agg(n_preds=("px", "size"), px=("px", "sum"), excess_px=("excess_px", "sum"),
             in_trespass_px=("in_trespass_px", "sum"))
        .assign(
            excess_share=lambda d: d.excess_px / d.px,
            in_trespass_share=lambda d: d.in_trespass_px / d.px,
        )
        .sort_values("px", ascending=False)
    )
    return STATES, class_errors, page_scores, pixel_totals


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Across all pages

    Mean is the average of per-page scores; pooled divides total pixels across
    all pages by total GT area, so large pages count for more. Overlap and
    trespass are reported as each state's share of GT pixels, which is what the
    picture shows; the MOTe Overlap and Trespass terms count extra coverage, so
    they can be larger.
    """)
    return


@app.cell
def _(STATES, mo, page_scores, pd, pixel_totals):
    _gt_px = pixel_totals[[s for s in STATES if s != "excess"]].sum(axis=1)
    _pooled = pixel_totals.sum()
    _gt_total = _gt_px.sum()
    summary = pd.DataFrame({
        "mean per page": page_scores[["mote", "missing", "overlap", "trespass", "excess"]].mean(),
        "median per page": page_scores[["mote", "missing", "overlap", "trespass", "excess"]].median(),
        "worst page": page_scores[["mote", "missing", "overlap", "trespass", "excess"]].max(),
    }).round(4)
    # Excess is outside the GT, so its share is of predicted pixels instead.
    _pred_px = _pooled.drop("missing").sum()
    pixel_share = pd.DataFrame({
        "pixels": _pooled,
        "share": (_pooled / _gt_total).where(_pooled.index != "excess", _pooled / _pred_px),
        "of": ["predicted" if s == "excess" else "GT" for s in _pooled.index],
    })
    mo.hstack(
        [
            mo.vstack([mo.md("**MOTe components**"), mo.ui.table(summary, selection=None)]),
            mo.vstack([mo.md("**Pixels by state (pooled)**"), mo.ui.table(pixel_share.round(4), selection=None)]),
        ],
        justify="start",
        gap=2,
    )
    return


@app.cell
def _(MOTE_COLORS, page_scores, pixel_totals, plt):
    """Per-page composition of the GT area, worst MOTe at the top."""
    _order = ["missing", "overlap", "trespass", "overlap_trespass"]
    _pt = pixel_totals.loc[page_scores.page]
    _gt_px = _pt[["covered"] + _order].sum(axis=1)
    _fig, _ax = plt.subplots(figsize=(10, 0.22 * len(_pt) + 1))
    _left = 0
    for _s in _order:
        _share = _pt[_s] / _gt_px
        _ax.barh(_pt.index, _share, left=_left, color=MOTE_COLORS[_s][:3], label=_s.replace("_", " + "))
        _left = _left + _share
    _ax.invert_yaxis()
    _ax.set_xlabel("share of GT pixels in an error state")
    _ax.tick_params(axis="y", labelsize=7)
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(loc="lower right", frameon=False)
    _ax.set_title("Where each page's error comes from (sorted by MOTe)")
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## By predicted class

    `excess_share`: fraction of that class's predicted pixels outside every GT
    region. `in_trespass_share`: fraction lying on GT pixels marked trespass,
    i.e. the class's predictions sit where another SSU's prediction already
    claimed the region, or reach across an SSU boundary.
    """)
    return


@app.cell
def _(class_errors, mo):
    mo.ui.table(class_errors.round(4), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pages

    Sorted by MOTe, worst first. `spacer_d_pars` is the parsing share of SpACER
    from `benchmark_spacer.py` (verbatim, cold), for comparing pixel error with
    the text it actually costs.
    """)
    return


@app.cell
def _(mo, page_scores):
    mo.ui.table(page_scores.round(4), selection=None, page_size=10)
    return


@app.cell
def _(mo, page_scores):
    page_picker = mo.ui.dropdown(
        options=list(page_scores.page),
        value=page_scores.page.iloc[0],
        label="Page",
        searchable=True,
    )
    page_picker
    return (page_picker,)


@app.cell
def _(
    class_palette,
    compute_class_masks,
    compute_mote_masks,
    exclude_picker,
    geometry_picker,
    gt_map,
    page_image,
    page_picker,
    page_preds,
    page_scores,
    plt,
    pred_classes,
    visualize_class_masks,
    visualize_mote_states,
):
    _page = page_picker.value
    _gt = gt_map(_page, geometry_picker.value)
    _preds = page_preds(_page, tuple(sorted(exclude_picker.value)))
    _img = page_image(_page)
    _s = page_scores.set_index("page").loc[_page]

    _fig, _axes = plt.subplots(1, 3, figsize=(21, 10))
    _axes[0].imshow(_img, cmap="gray", vmin=0, vmax=255)
    _axes[0].axis("off")
    _axes[0].set_title(_page)

    _patches = visualize_mote_states(_img, compute_mote_masks(_gt, _preds), _axes[1])
    _axes[1].legend(handles=_patches, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    _axes[1].set_title(
        f"MOTe {_s.mote:.3f}   M {_s.missing:.3f}   O {_s.overlap:.3f}   "
        f"T {_s.trespass:.3f}   E {_s.excess:.3f}"
    )

    if _preds:
        _cpatches = visualize_class_masks(
            _img, compute_class_masks(_preds, classes=pred_classes), class_palette(pred_classes), _axes[2]
        )
        _axes[2].legend(handles=_cpatches, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    else:
        _axes[2].imshow(_img, cmap="gray", vmin=0, vmax=255)
        _axes[2].axis("off")
    _axes[2].set_title(f"predicted classes ({len(_preds)} regions, {int(_s.n_gt)} GT SSUs)")

    plt.tight_layout()
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## By class

    The GT here is not the SSU map above. Each GT line takes the class of the
    hand-labelled region its centre falls in, and each SSU is split into runs of
    consecutive same-class lines, so an article's headline is its own unit
    rather than part of the body (`scripts/gt_prep/build_gt_classes.py`, which
    writes `data/gt_class_units.csv`). Units are painted as their lines'
    envelopes, smallest first, so where two touch the smaller one keeps the
    pixels, and then clipped to the SSU polygons used above, so the GT
    foreground is the same as the class-agnostic score's and only the class
    labels come from the units.

    Both sides are mapped onto one taxonomy: GT `advert` is text; predicted
    `headline` is header, predicted `header` (running heads) is masthead, and
    `list` is text. Every other class is kept as it is, so GT `other` has no
    predicted counterpart and its column shows what the parser called it.

    Scores are pooled over all pages (pixel counts summed, then normalised),
    with and without tables. Without tables, the GT table units and the table
    predictions are both removed. Per-class F1 is the multi-class Dice.
    """)
    return


@app.cell
def _(
    FRAME_H,
    FRAME_W,
    MaskInstance,
    ROOT,
    boxes_to_gt_ssu_map,
    gt_map,
    page_preds,
    pages,
    pd,
    pred_classes,
):
    from mote_error.class_metrics import (
        class_confusion_counts,
        finalize_class_counts,
        sum_class_counts,
    )

    GT_CLASS_MAP = {"advert": "text"}
    PRED_CLASS_MAP = {"headline": "header", "header": "masthead", "list": "text"}

    units_df = pd.read_csv(ROOT / "data/gt_class_units.csv")
    units_df["cls"] = units_df["class"].replace(GT_CLASS_MAP)
    units_df["unit_int"] = units_df.unit_id + 1
    # Smallest first: boxes_to_gt_ssu_map is first-write-wins.
    units_df = units_df.assign(_area=units_df.width * units_df.height).sort_values(
        ["page_id", "_area"], ignore_index=True
    )
    class_pages = [p for p in pages if p in set(units_df.page_id)]

    # Paragraph level: every unit split at the paragraph breaks of
    # build_gt_paragraphs.py, so the lines and their classes are unchanged and
    # only the partition is finer. Corrected mastheads stay whole, as their box
    # is hand-drawn rather than a line envelope.
    _lines = pd.read_csv(ROOT / "data/gt_line_boxes.csv")
    _paras = pd.read_csv(ROOT / "data/gt_paragraphs/paragraphs.csv")
    _para_of = {int(_i): _k for _k, _ids in enumerate(_paras.line_ids) for _i in _ids.split(";")}
    _parts = []
    for _u in units_df.itertuples():
        if _u.ssu_id == "masthead_corrected":
            _parts.append((_u.page_id, _u.cls, _u.x, _u.y, _u.x + _u.width, _u.y + _u.height))
            continue
        _ids = [int(_i) for _i in _u.line_ids.split(";")]
        _l = _lines.loc[_ids].assign(para=[_para_of[_i] for _i in _ids])
        _l = _l.assign(x1=_l.x + _l.width, y1=_l.y + _l.height)
        for _, _g in _l.groupby("para"):
            _parts.append((_u.page_id, _u.cls, _g.x.min(), _g.y.min(), _g.x1.max(), _g.y1.max()))
    para_units_df = pd.DataFrame(_parts, columns=["page_id", "cls", "x", "y", "x1", "y1"]).assign(
        width=lambda d: d.x1 - d.x, height=lambda d: d.y1 - d.y
    )
    para_units_df = para_units_df.assign(_area=para_units_df.width * para_units_df.height).sort_values(
        ["page_id", "_area"], ignore_index=True
    )
    para_units_df["unit_int"] = para_units_df.index + 1

    def class_gt_map(page, drop=(), level="unit"):
        """Unit id map, clipped to the SSU polygons: line envelopes include the
        spacing and ragged margins a mask parser leaves out, so unclipped they
        inflate Missing."""
        units = para_units_df if level == "paragraph" else units_df
        rows = units[(units.page_id == page) & ~units.cls.isin(drop)]
        gt = boxes_to_gt_ssu_map(
            rows.to_dict("records"), 2479, 3508, FRAME_W, FRAME_H, ssu_id_key="unit_int"
        )
        gt[gt_map(page, "polygon") == 0] = 0
        return gt, dict(zip(rows.unit_int, rows.cls))

    def class_preds(page, drop=()):
        mapped = [
            MaskInstance(mask=p.mask, label=PRED_CLASS_MAP.get(p.label, p.label), pred_id=p.pred_id)
            for p in page_preds(page, ())
        ]
        return [p for p in mapped if p.label not in drop]

    CLASSES = sorted(set(units_df.cls) | {PRED_CLASS_MAP.get(c, c) for c in pred_classes})
    return (
        CLASSES,
        class_confusion_counts,
        class_gt_map,
        class_pages,
        class_preds,
        finalize_class_counts,
        sum_class_counts,
    )


@app.cell
def _(
    CLASSES,
    class_confusion_counts,
    class_gt_map,
    class_pages,
    class_preds,
    finalize_class_counts,
    mo,
    sum_class_counts,
):
    TABLE_VARIANTS = {"with tables": (), "without tables": ("table",)}

    class_results = {}
    for _name, _drop in TABLE_VARIANTS.items():
        _classes = [c for c in CLASSES if c not in _drop]
        _total = None
        for _page in mo.status.progress_bar(class_pages, title=f"Class scores, {_name}"):
            _gt, _ssu_to_class = class_gt_map(_page, _drop)
            _counts = class_confusion_counts(_gt, _ssu_to_class, class_preds(_page, _drop), _classes)
            _total = _counts if _total is None else sum_class_counts(_total, _counts)
        class_results[_name] = (finalize_class_counts(_total), _total)
    return TABLE_VARIANTS, class_results


@app.cell
def _(class_results, mo, pd):
    """Per-class coverage precision, recall and F1, and Missing, pooled."""
    _frames = {}
    for _name, (_r, _counts) in class_results.items():
        _df = pd.DataFrame(
            {
                "GT share": _counts.gt_area / _counts.gt_area.sum(),
                "precision": _r.coverage_precision,
                "recall": _r.coverage_recall,
                "F1": _r.coverage_f1,
                "missing": _r.missing_rate,
            },
            index=_r.classes,
        )
        _df.loc["micro"] = [1.0, _r.micro_precision, _r.micro_recall, _r.micro_f1, float("nan")]
        _frames[_name] = _df
    class_scores = pd.concat(_frames, axis=1)
    mo.ui.table(class_scores.round(4), selection=None)
    return


@app.cell
def _(class_results, np, plt):
    """Coverage, overlap and trespass matrices: rows are predicted class, columns GT class."""

    def _draw(ax, m, classes, title):
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if m[i, j] > 0:
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if m[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("GT class")
        ax.set_ylabel("predicted class")
        ax.set_title(title)

    _fig, _axes = plt.subplots(len(class_results), 3, figsize=(15, 5 * len(class_results)))
    for _row, (_name, (_r, _)) in zip(np.atleast_2d(_axes), class_results.items()):
        for _ax, _m, _t in zip(
            _row,
            [_r.coverage_matrix, _r.overlap_matrix, _r.trespass_matrix],
            ["coverage", "overlap", "trespass"],
        ):
            _draw(_ax, _m, _r.classes, f"{_t}, {_name}")
    plt.tight_layout()
    plt.close(_fig)
    _fig
    return


@app.cell
def _(
    CLASSES,
    MaskInstance,
    class_gt_map,
    class_palette,
    class_preds,
    compute_class_masks,
    page_image,
    page_picker,
    plt,
    visualize_class_masks,
):
    """GT class units beside the mapped predicted classes, for the page picked above."""
    _page = page_picker.value
    _img = page_image(_page)
    _gt, _ssu_to_class = class_gt_map(_page)
    _gt_inst = [
        MaskInstance(mask=_gt == _u, label=_c, pred_id=int(_u))
        for _u, _c in _ssu_to_class.items()
        if (_gt == _u).any()
    ]
    _palette = class_palette(CLASSES)

    _fig, _axes = plt.subplots(1, 2, figsize=(14, 10))
    for _ax, _inst, _title in [
        (_axes[0], _gt_inst, f"GT class units ({len(_gt_inst)})"),
        (_axes[1], class_preds(_page), "predicted classes, mapped"),
    ]:
        if _inst:
            _patches = visualize_class_masks(
                _img, compute_class_masks(_inst, classes=CLASSES, shape=_img.shape), _palette, _ax
            )
            _ax.legend(handles=_patches, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
        else:
            _ax.imshow(_img, cmap="gray", vmin=0, vmax=255)
            _ax.axis("off")
        _ax.set_title(f"{_page}: {_title}")
    plt.tight_layout()
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## COCO mAP and F1

    MOTe is the measure of how the parser performs. These scores are here because
    they are what readers are used to. They are instance-level, on the mapped
    taxonomy of the section above, with masks matched by IoU
    (`mote_error.map_metric`, COCO `segm`, up to 500 predictions per page). A
    prediction only counts if it matches one GT region, so where MOTe gives
    partial credit, a column split in two scores as a miss here. The scores
    therefore depend on how the GT is divided, which is the weakness MOTe avoids,
    so they are given at two levels:

    **Class units** are the GT of the section above. **Paragraphs** are the
    generous case: the same units split at the paragraph breaks of
    `build_gt_paragraphs.py`, keeping corrected mastheads whole, which is close
    to the size of region the parser produces. Every line keeps its class and the
    GT foreground changes by under 0.1%, so only the partition differs. A
    paragraph that crosses a unit boundary is cut there, so there are more regions
    than the 1,694 paragraphs of `data/gt_paragraphs`.

    `AP` is AP@[.50:.05:.95]; `AP50` and `AP75` are at a single IoU. Precision,
    recall and F1 are at IoU 0.50 and use every prediction in the file, so they
    are one operating point, not the best one. The file holds nothing below
    confidence 0.25, which cuts off the tail of each precision-recall curve, so
    AP can only be understated by this.

    **all classes**: AP is the mean of the per-class APs, including GT `other`,
    which has no predicted counterpart and so scores 0. Precision, recall and F1
    pool TP, FP and FN over classes. **class-agnostic**: every label is set to
    one class, so this is the localisation score, and the gap to *all classes*
    is what class confusion costs.

    In the column-filled file, regions added by filling have no confidence.
    They are given 0, so they rank last.

    **Reading the two levels** (raw predictions, without tables). `text` F1 goes
    from 0.32 to 0.71 and AP50 from 0.22 to 0.65, while `masthead` is unchanged
    and `header` barely moves, as those are already about one region each. The
    same predictions on the same pixels score very differently depending only on
    how the GT is divided. Even on the generous level, F1 is 0.68 and mAP 0.16.
    """)
    return


@app.cell
def _(
    FRAME_H,
    FRAME_W,
    TABLE_VARIANTS,
    class_gt_map,
    class_pages,
    class_preds,
    mask_utils,
    mo,
    np,
    pd,
    pred_df,
):
    from mote_error.map_metric import MAPMetric

    _conf = pred_df.set_index(["page_id", "pred_id"]).confidence.fillna(0.0).to_dict()

    def _rle(mask):
        return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))

    def _score(instances, keep=None, relabel=None):
        """COCO scores over (preds, gts) per page, optionally for one class or
        with every label replaced."""
        metric = MAPMetric(iou_type="segm")
        for _preds, _gts in instances:
            metric.update(
                *(
                    [
                        {**a, "class": relabel or a["class"]}
                        for a in _anns
                        if keep is None or a["class"] == keep
                    ]
                    for _anns in (_preds, _gts)
                ),
                image_size=(FRAME_H, FRAME_W),
            )
        return metric.compute()

    def _variant(level, name, drop):
        # Encoded once: each page is scored once per class.
        _instances = []
        for _page in mo.status.progress_bar(class_pages, title=f"COCO scores, {level}, {name}"):
            _gt, _unit_to_class = class_gt_map(_page, drop, level)
            _instances.append((
                [
                    {
                        "class": _p.label,
                        "confidence": _conf[_page, _p.pred_id],
                        "segmentation": _rle(_p.mask),
                    }
                    for _p in class_preds(_page, drop)
                ],
                # A unit can be clipped away entirely, or lose all its pixels
                # to a smaller unit painted first.
                [
                    {"class": _c, "segmentation": _rle(_gt == _u)}
                    for _u, _c in _unit_to_class.items()
                    if (_gt == _u).any()
                ],
            ))

        _n_pred = pd.Series([a["class"] for _i in _instances for a in _i[0]]).value_counts()
        _n_gt = pd.Series([a["class"] for _i in _instances for a in _i[1]]).value_counts()
        _totals = ("all classes", "class-agnostic")
        _runs = {"all classes": _score(_instances), "class-agnostic": _score(_instances, relabel="region")}
        _runs |= {_c: _score(_instances, keep=_c) for _c in sorted(set(_n_pred.index) | set(_n_gt.index))}
        _df = pd.DataFrame.from_dict(
            {
                _k: {
                    "GT regions": _n_gt.sum() if _k in _totals else _n_gt.get(_k, 0),
                    "predictions": _n_pred.sum() if _k in _totals else _n_pred.get(_k, 0),
                    "AP": _r["map"],
                    "AP50": _r["map_50"],
                    "AP75": _r["map_75"],
                    "precision": _r["precision_50"],
                    "recall": _r["recall_50"],
                    "F1": _r["f1_50"],
                }
                for _k, _r in _runs.items()
            },
            orient="index",
        )
        # -1 is COCO's "undefined": nothing to score against.
        return _df.replace(-1.0, np.nan)

    coco_scores = {
        _level: pd.concat(
            {_name: _variant(_key, _name, _drop) for _name, _drop in TABLE_VARIANTS.items()}, axis=1
        ).convert_dtypes()
        for _level, _key in {"class units": "unit", "paragraphs": "paragraph"}.items()
    }
    mo.vstack([
        _x
        for _level, _df in coco_scores.items()
        for _x in (mo.md(f"**GT at the level of {_level}**"), mo.ui.table(_df.round(4), selection=None))
    ])
    return (coco_scores,)


if __name__ == "__main__":
    app.run()
