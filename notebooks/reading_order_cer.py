# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "numpy",
#     "matplotlib",
#     "seaborn",
#     "rapidfuzz",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CER under a reconstructed reading order

    SpACER compares bags of characters, so it is blind to the order they arrive
    in. That is the right property for scoring text extraction under parsing
    error, and the wrong one for answering "is this readable". CER answers the
    second question, but it needs both sides serialised into a single string —
    which needs a reading order, and the ground truth does not annotate one.

    The resolution is to *reconstruct* the reading order geometrically and apply
    **the same rule to every system, including the reference**. Any ordering
    convention then cancels between reference and hypothesis, and the residual
    CER is text error rather than a choice made here.

    ## The rule

    ```
    centres = modes of the line/region left-edge distribution
    column  = nearest centre to the left edge
    order   = sort by (column, y)
    ```

    Justified setting puts most lines exactly on their column's left edge, so
    that distribution is a few very sharp spikes. Full-width spans (the
    masthead) sit at a column-1 left edge with the smallest `y`, so they sort to
    the front without a special case. Imported from
    `scripts/build_ordered_text.py` rather than restated, so the rule cannot
    drift between the notebook and the text dumps it writes.

    Column count recovers on **49/49** annotated pages, checked independently
    from GT line geometry and from NLS line geometry.

    ## The four systems

    | | regions | text | reading order from |
    |---|---|---|---|
    | **reference** | GT lines | GT transcription | GT line geometry |
    | **original (NLS)** | pdfalto TextLines | the 2019 NLS text layer | its own line geometry |
    | **GT regions** | 425 GT SSUs | olmOCR @ 300 DPI | GT SSU column labels |
    | **predicted regions** | Mask2Former masks | olmOCR, cold and hybrid | the pipeline's own `read_order` |

    `GT regions` is OCR error in isolation — perfect regions, so anything left is
    misreading. `predicted regions` is the pipeline as it actually runs. `original`
    is what the corpus had before any of this. The benchmark crops are **300 DPI**,
    so the GT-region OCR is filtered to `_dpi300` to match the DPI the
    predicted-region crops were cut at.
    """)
    return


@app.cell
def _():
    import re
    import sys
    import unicodedata
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from rapidfuzz.distance import Levenshtein

    ROOT = Path(__file__).resolve().parent.parent

    # The reading-order rule lives in the script that writes the human-readable
    # text dumps. Importing it keeps one definition; a copy here would drift.
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_ordered_text import ORDER_OFFSET, page_order_map, read_nls_lines, reading_order

    sns.set_theme(style="whitegrid", context="notebook")
    STAT_PAL = dict(zip(["mean", "median"], sns.color_palette("Dark2", n_colors=2)))
    return (
        Levenshtein,
        ORDER_OFFSET,
        Path,
        ROOT,
        STAT_PAL,
        mo,
        np,
        page_order_map,
        pd,
        plt,
        re,
        read_nls_lines,
        reading_order,
        sns,
        unicodedata,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Normalisation

    Three variants, because the systems are not comparable under one.

    `verbatim` is what the SpACER paper uses, kept identical so these numbers sit
    beside the published table. `plain` additionally strips markdown and HTML —
    olmOCR is *instructed* to emit them, and none of it exists in the GT, so
    without this the olmOCR systems are charged for formatting the page rather
    than for misreading it. `plain_dehyph` further removes end-of-line hyphens.

    That last one is not cosmetic. **11.0% of NLS lines end in a hyphen against
    0.1% of GT lines** — the NLS transcription keeps the compositor's line-break
    hyphens and the GT drops them. That is a transcription convention, not a
    recognition error, and under `plain` it is charged to the NLS system as
    roughly 2,100 spurious insertions across the corpus. Report `plain` for
    continuity with the existing benchmark and `plain_dehyph` when the question
    is which system reads better.
    """)
    return


@app.cell
def _(re, unicodedata):
    def _common(text):
        text = str(text).lower()
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[‘’‚‛‹›`]", "'", text)
        text = re.sub(r"[“”„‟«»]", '"', text)
        text = re.sub(r"[–—―‒]", "-", text)
        text = text.replace("\xa0", " ")
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        return re.sub(r" +", " ", text).strip()

    def _strip_markup(text):
        text = re.sub(r"<[^>]+>", " ", str(text))  # olmOCR renders tables as HTML
        text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links / images, keep alt
        text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)  # ATX headings
        text = re.sub(r"[*_`|]+", "", text)  # emphasis, code, table pipes
        return re.sub(r"^\s*[-=:]{3,}\s*$", "", text, flags=re.MULTILINE)  # rules / seps

    def norm_verbatim(text):
        return _common(text)

    def norm_plain(text):
        return _common(_strip_markup(text))

    def norm_plain_dehyph(text):
        # Only a hyphen followed by whitespace, so mid-line compounds ("red-hot")
        # are untouched. The GT joins its broken words with a space, so this
        # collapses to a space rather than to nothing.
        return re.sub(r"-\s+", " ", _common(_strip_markup(text))).strip()

    NORMALISERS = {
        "verbatim": norm_verbatim,
        "plain": norm_plain,
        "plain_dehyph": norm_plain_dehyph,
    }
    return (NORMALISERS,)


@app.cell
def _(ROOT, pd):
    """Inputs. Page 0017 has no GT annotation, so 49 pages of 50 are scorable."""
    GT_OCR_DPI = 300  # the DPI the predicted-region crops were cut at
    EXCLUDE_LABELS = {"table"}  # GT never transcribed tables; see the caveat cell

    gt_lines = pd.read_csv(ROOT / "data/gt_line_boxes.csv")
    gt_ssus = pd.read_csv(ROOT / "data/spiritualist_gt_ssu_bboxes.csv")
    mapping = pd.read_csv(ROOT / "data/gt_file_date_mapping.csv")

    # S*: olmOCR on GT regions. custom_id is "<page_id>_<ssu_id>_dpi<N>".
    _gt_ocr = pd.read_csv(ROOT / "output/ocr_batches/legacy_column_crops/dpi_olmocr/results.csv")
    _gt_ocr = _gt_ocr[_gt_ocr.custom_id.str.endswith(f"_dpi{GT_OCR_DPI}")].copy()
    _stem = _gt_ocr.custom_id.str.removesuffix(f"_dpi{GT_OCR_DPI}")
    _split = _stem.str.extract(r"^(?P<page_id>\d{4}_p\d{3})_(?P<ssu_id>ssu_.+)$")
    gt_ocr = pd.concat([_gt_ocr.reset_index(drop=True), _split.reset_index(drop=True)], axis=1)
    assert gt_ocr.page_id.notna().all(), "unparsed GT-OCR custom_id"

    # S: olmOCR on predicted regions. Both passes carry the manifest's read_order.
    _cold = pd.read_parquet(ROOT / "data/benchmark_spacer/results_pred_ocr.parquet")
    _hybrid = pd.read_parquet(ROOT / "data/benchmark_spacer/final_dataset.parquet")
    pred_passes = {
        "cold": _cold.rename(columns={"ocr_text": "text"})[
            ["page_id", "read_order", "label", "text"]
        ],
        "hybrid": _hybrid.rename(columns={"text": "text"})[
            ["page_id", "read_order", "label", "text"]
        ],
    }
    pred_passes = {
        k: v[~v.label.isin(EXCLUDE_LABELS)].reset_index(drop=True) for k, v in pred_passes.items()
    }

    pages = sorted(mapping.filename.str.removesuffix(".jpg"))
    return EXCLUDE_LABELS, GT_OCR_DPI, gt_lines, gt_ocr, gt_ssus, mapping, pages, pred_passes


@app.cell
def _(np, pd, reading_order):
    def gt_ssu_order(page_ssus: pd.DataFrame) -> list[int]:
        """Reading order over GT SSUs, from the column index in the SSU id.

        `ssu_<semantic>_col_<k>` already names the column, so no detection is
        needed here. `ssu_masthead` and `ssu_other_tr_*` carry no column, and are
        full-width spans; assigning them to the column whose origin is nearest
        their left edge puts the masthead at the top of column 1, which is where
        it reads.
        """
        col = page_ssus.ssu_id.str.extract(r"_col_(\d+)$")[0].astype("float")
        labelled = page_ssus[col.notna()]
        if labelled.empty:
            return list(np.argsort(page_ssus.y.to_numpy()))
        origins = labelled.groupby(col[col.notna()]).x.min().sort_index()
        filled = col.to_numpy(float).copy()
        for i, (c, x) in enumerate(zip(filled, page_ssus.x.to_numpy(float))):
            if np.isnan(c):
                filled[i] = origins.index[np.abs(origins.to_numpy() - x).argmin()]
        y = page_ssus.y.to_numpy(float)
        return sorted(range(len(page_ssus)), key=lambda i: (filled[i], y[i]))
    return (gt_ssu_order,)


@app.cell
def _(
    ORDER_OFFSET,
    ROOT,
    gt_lines,
    gt_ocr,
    gt_ssu_order,
    gt_ssus,
    mapping,
    np,
    page_order_map,
    pages,
    pd,
    pred_passes,
    read_nls_lines,
    reading_order,
):
    """Serialise every system to one string per page, before normalisation.

    Ordering is done once, on raw text; the normalisers are applied afterwards so
    the same serialisation is reused across all three variants.
    """
    _order_maps = {f: page_order_map(f) for f in mapping.nls_folder.unique()}
    _map_by_page = {r.filename.removesuffix(".jpg"): r for r in mapping.itertuples()}

    streams = {}
    ncols = {}
    for _page in pages:
        _row = _map_by_page[_page]

        # reference: GT lines, geometric rule
        _g = gt_lines[gt_lines.page_id == _page]
        _gx, _gy, _gw = (
            _g.x.to_numpy(float),
            _g.y.to_numpy(float),
            _g.width.to_numpy(float),
        )
        _gorder, _gk, _ = reading_order(_gx, _gy, _gw)
        _gtexts = [str(t) for t in _g.line_text]

        # original: NLS pdfalto lines, same rule in its own coordinate frame
        _order_no = _row.page_in_issue + ORDER_OFFSET.get(_row.nls_folder, 0)
        _fid = _order_maps[_row.nls_folder][_order_no]
        _lines, _ = read_nls_lines(_row.nls_folder, _fid)
        _arr = np.array([(a, b, c) for a, b, c, _t in _lines], float)
        _ntexts = [t for *_r, t in _lines]
        _norder, _nk, _ = reading_order(_arr[:, 0], _arr[:, 1], _arr[:, 2])

        # GT regions: olmOCR on the 425 GT SSUs, ordered by SSU column label
        _s = gt_ssus[gt_ssus.page_id == _page].reset_index(drop=True)
        _sorder = gt_ssu_order(_s)
        _texts_by_ssu = dict(
            zip(gt_ocr[gt_ocr.page_id == _page].ssu_id, gt_ocr[gt_ocr.page_id == _page].ocr_text)
        )
        _star = [_texts_by_ssu.get(_s.ssu_id.iloc[i], "") for i in _sorder]

        entry = {
            "reference": " ".join(_gtexts[i] for i in _gorder),
            "original (NLS)": " ".join(_ntexts[i] for i in _norder),
            "GT regions": " ".join(str(t) for t in _star if t == t),
        }
        # predicted regions: the pipeline's own read_order
        for _name, _frame in pred_passes.items():
            _p = _frame[_frame.page_id == _page].sort_values("read_order")
            entry[f"predicted regions ({_name})"] = " ".join(
                str(t) for t in _p.text if isinstance(t, str)
            )
        streams[_page] = entry
        ncols[_page] = {"gt_cols": _gk, "nls_cols": _nk}

    ncols_df = pd.DataFrame(ncols).T
    print(
        f"{len(streams)} pages serialised; column count agrees between GT and NLS "
        f"geometry on {(ncols_df.gt_cols == ncols_df.nls_cols).sum()}/{len(ncols_df)} pages"
    )
    return ncols_df, streams


@app.cell
def _(Levenshtein, NORMALISERS, pd, streams):
    """Per-page CER for every system under every normalisation."""
    SYSTEMS = [
        "original (NLS)",
        "GT regions",
        "predicted regions (cold)",
        "predicted regions (hybrid)",
    ]

    _rows = []
    for _norm_name, _norm in NORMALISERS.items():
        for _page, _entry in streams.items():
            _ref = _norm(_entry["reference"])
            for _sys in SYSTEMS:
                _hyp = _norm(_entry[_sys])
                _rows.append(
                    {
                        "normalisation": _norm_name,
                        "system": _sys,
                        "page": _page,
                        "ref_chars": len(_ref),
                        "hyp_chars": len(_hyp),
                        "cer": Levenshtein.distance(_ref, _hyp) / max(1, len(_ref)),
                    }
                )
    cer_df = pd.DataFrame(_rows)
    return SYSTEMS, cer_df


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mean and median CER

    Mean and median say different things and the gap is the finding. A handful of
    pages where the greedy decode collapsed carry the mean; the median page never
    notices them. Read the mean as what the corpus costs and the median as what a
    typical page costs.
    """)
    return


@app.cell
def _(SYSTEMS, cer_df):
    summary = (
        cer_df.groupby(["normalisation", "system"])
        .cer.agg(["mean", "median", "std", "min", "max"])
        .round(4)
        .reset_index()
    )
    summary["system"] = summary.system.astype("category").cat.set_categories(SYSTEMS)
    summary = summary.sort_values(["normalisation", "system"]).reset_index(drop=True)
    summary
    return (summary,)


@app.cell
def _(SYSTEMS, cer_df):
    """Headline table: the normalisation that is fair to every system."""
    NORM = "plain_dehyph"

    headline = (
        cer_df[cer_df.normalisation == NORM]
        .groupby("system")
        .cer.agg(["mean", "median"])
        .reindex(SYSTEMS)
        .round(4)
    )
    headline
    return NORM, headline


@app.cell
def _(NORM, SYSTEMS, cer_df, np, pd):
    """Character-weighted CER — the corpus rate rather than the page mean.

    Pages differ in length by about 2x, so an unweighted page mean is not the
    rate the corpus actually experiences.
    """
    _d = cer_df[cer_df.normalisation == NORM]
    charweighted = (
        _d.assign(err=_d.cer * _d.ref_chars)
        .groupby("system")
        .apply(lambda g: g.err.sum() / g.ref_chars.sum(), include_groups=False)
        .reindex(SYSTEMS)
        .round(4)
        .rename("cer_charweighted")
        .to_frame()
    )
    charweighted
    return (charweighted,)


@app.cell(hide_code=True)
def _(NORM, SYSTEMS, cer_df, mo, plt, sns):
    def _plot():
        d = cer_df[cer_df.normalisation == NORM]
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

        sns.boxplot(
            data=d, x="system", y="cer", order=SYSTEMS, ax=axes[0],
            hue="system", hue_order=SYSTEMS, legend=False,
            palette="Dark2", showfliers=False, width=0.55,
        )
        sns.stripplot(
            data=d, x="system", y="cer", order=SYSTEMS, ax=axes[0],
            color="0.25", size=3, alpha=0.55, jitter=0.18,
        )
        axes[0].set_title(f"Per-page CER ({NORM})")
        axes[0].set_xlabel("")
        axes[0].set_ylabel("CER")
        axes[0].tick_params(axis="x", rotation=18)

        agg = d.groupby("system").cer.agg(["mean", "median"]).reindex(SYSTEMS)
        agg.plot.bar(ax=axes[1], color=["#1b9e77", "#d95f02"], width=0.75)
        axes[1].set_title("Mean vs median CER")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("CER")
        axes[1].tick_params(axis="x", rotation=18)
        axes[1].legend(title="")
        for c in axes[1].containers:
            axes[1].bar_label(c, fmt="%.3f", fontsize=8, padding=2)

        fig.tight_layout()
        return fig

    mo.vstack([mo.md("### Distribution and aggregate"), _plot()])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What the ordering is worth

    The same NLS text scored against its own document order rather than the
    reconstructed one. pdfalto emits lines in PDF content-stream order, which is
    column-major on most pages and badly wrong on a few; the difference is the
    value of the reconstruction, and it is almost all in the tail.
    """)
    return


@app.cell
def _(
    Levenshtein,
    NORM,
    NORMALISERS,
    ORDER_OFFSET,
    mapping,
    np,
    page_order_map,
    pages,
    pd,
    read_nls_lines,
    streams,
):
    _norm = NORMALISERS[NORM]
    _order_maps = {f: page_order_map(f) for f in mapping.nls_folder.unique()}
    _map_by_page = {r.filename.removesuffix(".jpg"): r for r in mapping.itertuples()}

    _rows = []
    for _page in pages:
        _row = _map_by_page[_page]
        _order_no = _row.page_in_issue + ORDER_OFFSET.get(_row.nls_folder, 0)
        _lines, _ = read_nls_lines(_row.nls_folder, _order_maps[_row.nls_folder][_order_no])
        _native = _norm(" ".join(t for *_r, t in _lines))
        _ref = _norm(streams[_page]["reference"])
        _recon = _norm(streams[_page]["original (NLS)"])
        _rows.append(
            {
                "page": _page,
                "cer_native_order": Levenshtein.distance(_ref, _native) / max(1, len(_ref)),
                "cer_reconstructed": Levenshtein.distance(_ref, _recon) / max(1, len(_ref)),
            }
        )
    order_effect = pd.DataFrame(_rows)
    order_effect["delta"] = order_effect.cer_reconstructed - order_effect.cer_native_order
    order_summary = order_effect[["cer_native_order", "cer_reconstructed"]].agg(
        ["mean", "median", "max"]
    ).round(4)
    order_summary
    return order_effect, order_summary


@app.cell
def _(order_effect):
    """Pages the reconstruction rescues, worst first."""
    order_effect.nsmallest(8, "delta").round(4).reset_index(drop=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Caveats

    **The table asymmetry.** The GT never transcribed tables, so their text has no
    reference behind it. The predicted-region systems drop `label == "table"`
    regions, matching the SpACER benchmark. pdfalto emits no labels at all, so the
    NLS system cannot make the same exclusion and is charged for every character
    it read inside a table. Measured separately, the text no GT region claims is
    about **0.9%** of the NLS character stream, concentrated on two or three
    pages — small, but it runs one way, against NLS.

    **`GT regions` is not available for the NLS system.** Isolating OCR error
    requires re-running the engine on GT regions, and the 2019 NLS engine exists
    only as its output. So there is no `d_ocr` equivalent for the original OCR,
    and its CER here is an end-to-end number that mixes recognition with
    line-finding.

    **Column recovery is not article recovery.** The rule recovers the column
    count on 49/49 pages, but GT SSUs are *articles*, and there are about 2.2 of
    them per column. A reading order good enough for CER says nothing about
    whether article boundaries were found — that is what `d_pars` and COTe in
    `benchmark_spacer.py` are for, and CER cannot substitute for them.

    **Format coverage.** All 49 annotated pages are 3- or 4-column large format
    from 1869–70. A random sample of un-annotated corpus pages came back
    predominantly **2-column** in a smaller page size, so every number here
    describes a layout that may be a minority of the 6,316-page corpus.
    """)
    return


@app.cell
def _(ROOT, cer_df, ncols_df):
    """Persist for the write-up."""
    _out = ROOT / "data/benchmark_spacer/reading_order_cer.parquet"
    _out.parent.mkdir(parents=True, exist_ok=True)
    cer_df.to_parquet(_out, index=False)
    print(f"{len(cer_df)} rows -> {_out}")
    print(f"columns detected per page:\n{ncols_df.value_counts().to_string()}")
    return


if __name__ == "__main__":
    app.run()
