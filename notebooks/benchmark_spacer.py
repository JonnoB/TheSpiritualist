# This notebook deliberately carries no PEP-723 script header. It runs in the
# project venv:
#
#     uv pip install -e /home/jbantu/cotescore   # once
#     marimo edit notebooks/benchmark_spacer.py
#
# A script header would make marimo offer to run the notebook sandboxed, and a
# sandbox cannot work here. marimo builds one with `uv run --isolated
# --no-project --with-requirements <names>`, passing only the dependency *names*
# -- so `[tool.uv.sources]` is dropped and `cotescore` resolves from PyPI, which
# is still 0.1.0 and has no `compute_canvas`. The version this notebook needs
# (0.2.0) exists only in the local working copy, so the ambient environment is
# the only place it can come from. Restore the header once 0.2.0 is published.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # SpACER on the Mask2Former benchmark predictions

    The 50 ground-truth pages are held out of the production corpus, so this is the
    one place where the segmentation the whole pipeline rests on can be scored
    against a reference. SpACER decomposes end-to-end text-extraction error into
    the part the *parser* is responsible for and the part the *OCR* is responsible
    for, which a single CER number cannot do — under page-parsing error, CER is
    undefined.

    Four character distributions, per page:

    | | distribution | what it is | source |
    |---|---|---|---|
    | **Q** | ground truth | every GT character, with a pixel midpoint and a GT SSU id | `characters_inferred.parquet` |
    | **R** | parsing | the GT characters whose midpoint falls inside a **predicted mask** | Q ⋈ the RLE masks |
    | **S\*** | OCR | olmOCR run on the **GT** regions — OCR error in isolation | `dpi_olmocr` results, dpi300 |
    | **S** | total | olmOCR run on the **predicted** regions — the pipeline as it actually runs | `results_pred_ocr.parquet` |

    From which: `d_pars` = SpACER(R, Q) — text the parser lost or double-counted;
    `d_ocr` = SpACER(S\*, Q) — misread characters given perfect regions;
    `d_int` = SpACER(S, R) — error that exists only because the two interact;
    `d_total` = SpACER(S, Q) — the end-to-end quantity the corpus actually has.

    **Coordinate frames line up exactly.** Predictions are RLE over a 992×1403
    inference frame, which is a 120-DPI downsample of `spiritualist_images_original`
    (2479×3508) — the same frame the GT characters, GT SSU boxes and GT OCR crops
    live in. One scale factor per axis, no registration.

    **R uses the same geometry the crops used.** `build_pred_crops.py` cut
    *mask-shaped* crops and wrote the exact (dilated) mask back into the manifest as
    RLE. This notebook decodes that RLE rather than re-deriving it, so the
    mask-versus-bbox choice cannot leak into `d_int` as phantom interaction error.

    **S comes in passes.** `cold` is the greedy temperature-0 decode. `hybrid` is
    the production arrangement: the router picks the regions most likely to have
    collapsed and those are replaced by a temperature-1 resample. The hybrid row is
    the number the corpus actually carries.
    """)
    return


@app.cell
def _():
    import json
    import re
    import unicodedata
    from collections import Counter, defaultdict
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image
    from pycocotools import mask as mask_utils

    from cotescore import (
        RegionChars,
        RegionPixels,
        cdd_decomp_spatial,
        cote_score,
        spacer,
        spacer_decomp_spatial,
    )
    from cotescore._distributions import build_R_spatial
    from cotescore.adapters import boxes_to_gt_ssu_map, compute_canvas

    return (
        Counter,
        Image,
        Path,
        RegionChars,
        RegionPixels,
        boxes_to_gt_ssu_map,
        build_R_spatial,
        compute_canvas,
        cote_score,
        defaultdict,
        json,
        mask_utils,
        mo,
        np,
        pd,
        plt,
        re,
        spacer,
        spacer_decomp_spatial,
        unicodedata,
    )


@app.cell
def _(re, unicodedata):
    """Text normalisation.

    `verbatim` is the normalisation the SpACER paper uses, kept identical so these
    numbers sit alongside the published parsing-model comparison.

    `plain` additionally strips markdown and HTML. olmOCR is instructed to emit
    markdown — headings, bold, HTML tables — none of which exists in the GT
    character stream, so those characters land as insertions. They inflate `d_ocr`
    and `d_total` together (both come from olmOCR), leaving the decomposition
    interpretable, but the absolute level is not comparable to a plain-text OCR
    engine. Reporting both separates "the model misread the page" from "the model
    formatted the page".
    """

    def _normalize_common(text):
        text = text.lower()
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[‘’‚‛‹›`]", "'", text)
        text = re.sub(r"[“”„‟«»]", '"', text)
        text = re.sub(r"[–—―‒]", "-", text)
        text = text.replace("\xa0", " ")
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        return re.sub(r" +", " ", text).strip()

    def norm_verbatim(text):
        return _normalize_common(text)

    def norm_plain(text):
        text = re.sub(r"<[^>]+>", " ", text)  # HTML tags (olmOCR renders tables as HTML)
        text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images / links, keep alt text
        text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)  # ATX headings
        text = re.sub(r"[*_`|]+", "", text)  # emphasis, code, table pipes
        text = re.sub(r"^\s*[-=:]{3,}\s*$", "", text, flags=re.MULTILINE)  # rules / table seps
        return _normalize_common(text)

    NORMALISERS = {"verbatim": norm_verbatim, "plain": norm_plain}
    return (NORMALISERS,)


@app.cell
def _(Path, pd):
    """Paths, inputs, and the analysis-side class filter."""
    ROOT = Path(__file__).resolve().parent.parent

    CHARS_PATH = ROOT / "data/benchmark_spacer/characters_inferred.parquet"
    REGIONS_PATH = ROOT / "data/benchmark_spacer/pred_regions.parquet"
    PREDICTIONS_PATH = ROOT / "data/spiritualist_benchmark_predictions.jsonl"
    GT_BBOX_PATH = ROOT / "data/spiritualist_gt_ssu_bboxes.csv"
    GT_OCR_PATH = ROOT / "output/ocr_batches/legacy_column_crops/dpi_olmocr/results.csv"
    COLD_PATH = ROOT / "data/benchmark_spacer/results_pred_ocr.parquet"
    HYBRID_PATH = ROOT / "data/benchmark_spacer/final_dataset.parquet"
    ROUTING_PATH = ROOT / "data/benchmark_spacer/routing.parquet"
    OUT_PATH = ROOT / "data/benchmark_spacer/decomposition.parquet"

    GT_OCR_DPI = 300  # match the DPI the predicted-region crops were cut at

    # Classes the ground truth never transcribed. Their OCR text has no reference
    # behind it, so every character it contributes is an insertion that no part of
    # the pipeline could have avoided. Excluded here rather than in the manifest:
    # these regions *were* sent, and the manifest must keep saying so.
    EXCLUDE_LABELS = {"table"}

    # --- Q: GT characters, midpoints in the 2479x3508 frame ---
    chars_df = pd.read_parquet(CHARS_PATH)
    chars_df = chars_df[chars_df["char_text"] != " "].reset_index(drop=True)
    chars_df["cx"] = (chars_df["x"] + chars_df["w"] / 2).astype(int)
    chars_df["cy"] = (chars_df["y"] + chars_df["h"] / 2).astype(int)

    # --- predicted regions: geometry + the exact mask each crop used ---
    regions_all = pd.read_parquet(REGIONS_PATH)
    regions_df = regions_all[~regions_all.label.isin(EXCLUDE_LABELS)].reset_index(drop=True)

    # --- S*: olmOCR on GT regions. custom_id is "<page_id>_<ssu_id>_dpi<N>" ---
    _gt_ocr = pd.read_csv(GT_OCR_PATH)
    _gt_ocr = _gt_ocr[_gt_ocr["custom_id"].str.endswith(f"_dpi{GT_OCR_DPI}")].reset_index(drop=True)
    _stem = _gt_ocr["custom_id"].str.removesuffix(f"_dpi{GT_OCR_DPI}")
    _split = _stem.str.extract(r"^(?P<page_id>\d{4}_p\d{3})_(?P<ssu_id>ssu_.+)$")
    gt_ocr_df = pd.concat([_gt_ocr, _split], axis=1)
    assert gt_ocr_df["page_id"].notna().all(), "unparsed GT-OCR custom_id"

    # --- S: one frame per OCR pass, keyed by custom_id and joined back to the
    # manifest so the pass artifacts need not carry the geometry themselves ---
    def _load_pass(path, text_col):
        df = pd.read_parquet(path)
        cols = ["custom_id", text_col] + [c for c in ("finish_reason", "error") if c in df.columns]
        return (
            df[cols]
            .rename(columns={text_col: "text"})
            .merge(
                regions_df[["custom_id", "page_id", "pred_id", "label"]],
                on="custom_id",
                how="inner",
            )
        )

    ocr_passes = {
        "cold": _load_pass(COLD_PATH, "ocr_text"),
        "hybrid": _load_pass(HYBRID_PATH, "text"),
    }

    routing_df = pd.read_parquet(ROUTING_PATH)
    gt_ssu_df = pd.read_csv(GT_BBOX_PATH)
    scorable_pages = sorted(set(chars_df["page_id"]) & set(regions_df["page_id"]))
    return (
        EXCLUDE_LABELS,
        OUT_PATH,
        PREDICTIONS_PATH,
        chars_df,
        gt_ocr_df,
        gt_ssu_df,
        ocr_passes,
        regions_all,
        regions_df,
        routing_df,
        scorable_pages,
    )


@app.cell
def _(
    EXCLUDE_LABELS,
    chars_df,
    gt_ocr_df,
    ocr_passes,
    pd,
    regions_all,
    regions_df,
    scorable_pages,
):
    """Inputs — one row per distribution.

    Page 0017 has no GT annotation, so its regions are cropped and OCR'd but
    cannot be scored; it is the difference between 50 pages and 49.
    """
    _rows = [
        {
            "part": "Q (GT characters)",
            "n": len(chars_df),
            "detail": f"{chars_df.page_id.nunique()} pages, "
            f"{chars_df.groupby(['page_id', 'ssu_id']).ngroups} GT SSUs",
        },
        {
            "part": "R (predicted masks)",
            "n": len(regions_df),
            "detail": f"median fill {regions_df.mask_fill.median():.2f}, "
            f"{regions_df.dilate_px.iloc[0]}px dilation @120DPI, "
            f"{regions_df.geometry.iloc[0]} / {regions_df.fill_mode.iloc[0]}",
        },
        {
            "part": "excluded regions",
            "n": int(regions_all.label.isin(EXCLUDE_LABELS).sum()),
            "detail": f"labels {sorted(EXCLUDE_LABELS)} — cropped and sent, but never "
            "transcribed by the GT, so scoring them would charge the pipeline "
            "for text that has no reference",
        },
        {"part": "S* (OCR on GT regions)", "n": len(gt_ocr_df), "detail": "dpi300"},
    ]
    for _name, _frame in ocr_passes.items():
        _capped = int((_frame.finish_reason == "length").sum()) if "finish_reason" in _frame else 0
        _rows.append(
            {
                "part": f"S ({_name})",
                "n": int(_frame.text.notna().sum()),
                "detail": f"of {len(_frame)} regions, {_capped} hit the token cap",
            }
        )
    _rows.append({"part": "scored pages", "n": len(scorable_pages), "detail": "of 50 GT pages"})

    inputs_df = pd.DataFrame(_rows)
    inputs_df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Building R from the masks

    `build_R_from_region_pixels` joins GT characters to predicted regions on exact
    pixel coordinates, and it only ever queries character midpoints — so passing a
    `RegionPixels` restricted to *midpoint pixels that fall inside a mask* gives an
    identical R to passing all ~8.7M mask pixels per page, which would be
    intractable. Region membership is a property of the pixel, so the restriction
    cannot mislabel a character.

    A character inside *k* overlapping masks is counted *k* times. The raw
    segmentation is overlap-free by design — verified below, 0 overlapping pairs
    across all 49 pages — so any duplication here is the 1px crop dilation, and it
    is real: both crops contain the boundary character, so both OCR outputs emit
    it. The `nodilate` column prices that trade against the characters dilation
    recovers.
    """)
    return


@app.cell
def _(RegionPixels, mask_utils, np):
    def decode_region_mask(row) -> np.ndarray:
        """Decode the exact (dilated) mask the crop for this region was cut from."""
        return mask_utils.decode(
            {"size": [int(row.rle_h), int(row.rle_w)], "counts": row.rle_counts.encode()}
        ).astype(bool)

    def char_to_mask_coords(xs, ys, page_w, page_h, rle_w, rle_h):
        """Map 300-DPI character midpoints onto the 120-DPI mask grid.

        Uses the +0.5 convention Pillow's NEAREST resize used when the crop was
        cut, so a character sits inside the mask here exactly when its pixels
        survived into the crop that was sent for OCR.
        """
        mx = np.floor((xs + 0.5) * rle_w / page_w).astype(int)
        my = np.floor((ys + 0.5) * rle_h / page_h).astype(int)
        return np.clip(mx, 0, rle_w - 1), np.clip(my, 0, rle_h - 1)

    def pixels_from_masks(xs, ys, mx, my, masks) -> RegionPixels:
        """RegionPixels over character-midpoint pixels, keyed by region id."""
        rids, pxs, pys = [], [], []
        for rid, mask in masks:
            hit = mask[my, mx]
            if hit.any():
                rids.append(np.full(int(hit.sum()), rid, dtype=np.intp))
                pxs.append(xs[hit])
                pys.append(ys[hit])
        if not rids:
            empty = np.empty(0, dtype=np.intp)
            return RegionPixels(region_ids=empty, xs=empty, ys=empty)
        return RegionPixels(
            region_ids=np.concatenate(rids), xs=np.concatenate(pxs), ys=np.concatenate(pys)
        )

    def bbox_array(page_regions) -> np.ndarray:
        """The same regions as axis-aligned boxes in the character frame.

        Only used for the geometry-sensitivity read on `d_pars`: it is what the
        parsing error would have been had the masks been reduced to bounding
        boxes, as every other parsing model in the SpACER comparison is.
        """
        page_w = int(page_regions.page_w.iloc[0])
        page_h = int(page_regions.page_h.iloc[0])
        sx = page_w / int(page_regions.rle_w.iloc[0])
        sy = page_h / int(page_regions.rle_h.iloc[0])
        return page_regions[["bx", "by", "bw", "bh"]].to_numpy(float) * np.array([sx, sy, sx, sy])

    def join_texts(texts, normalise) -> str:
        """Words -> space-free character stream, matching the GT character bag."""
        joined = " ".join(str(t) for t in texts if t is not None and t == t)
        return normalise(joined).replace(" ", "")

    return (
        bbox_array,
        char_to_mask_coords,
        decode_region_mask,
        join_texts,
        pixels_from_masks,
    )


@app.cell
def _(
    EXCLUDE_LABELS,
    PREDICTIONS_PATH,
    defaultdict,
    json,
    mask_utils,
    np,
    regions_all,
):
    """Undilated masks, straight from the prediction JSONL.

    Two uses: the dilation sensitivity column, and confirming that the raw
    segmentation really is overlap-free, since every duplication figure in this
    notebook is interpreted on that basis.
    """
    _keep_ids = set(regions_all.loc[~regions_all.label.isin(EXCLUDE_LABELS), "custom_id"])

    raw_masks = defaultdict(list)
    _raw_rles = defaultdict(list)
    with PREDICTIONS_PATH.open() as _fh:
        _per_page = defaultdict(list)
        for _line in _fh:
            if _line.strip():
                _rec = json.loads(_line)
                _per_page[_rec["filename"].rsplit(".", 1)[0]].append(_rec)

    for _page, _recs in _per_page.items():
        for _pred_id, _rec in enumerate(_recs):
            _custom_id = f"{_page}_r{_pred_id:03d}_{_rec['class']}"
            if _custom_id not in _keep_ids:
                continue
            _rle = {"size": _rec["rle"]["size"], "counts": _rec["rle"]["counts"].encode()}
            _raw_rles[_page].append(_rle)
            raw_masks[_page].append((_pred_id, mask_utils.decode(_rle).astype(bool)))

    overlap_pairs = {}
    for _page, _rles in _raw_rles.items():
        if len(_rles) < 2:
            overlap_pairs[_page] = 0
            continue
        _ious = np.array(mask_utils.iou(_rles, _rles, [0] * len(_rles)))
        overlap_pairs[_page] = int((np.triu(_ious, 1) > 0).sum())

    print(
        f"raw segmentation: {sum(overlap_pairs.values())} overlapping mask pair(s) "
        f"over {len(overlap_pairs)} pages"
    )
    return (raw_masks,)


@app.cell
def _(
    Counter,
    NORMALISERS,
    OUT_PATH,
    RegionChars,
    bbox_array,
    build_R_spatial,
    char_to_mask_coords,
    chars_df,
    decode_region_mask,
    gt_ocr_df,
    join_texts,
    np,
    ocr_passes,
    pd,
    pixels_from_masks,
    raw_masks,
    regions_df,
    scorable_pages,
    spacer,
    spacer_decomp_spatial,
):
    """Per-page decomposition, over normalisations x OCR passes.

    The mask decode and the character-to-pixel join are the expensive part and
    depend on neither the normalisation nor the OCR pass, so they are computed
    once per page and reused.
    """
    _records = []
    _geometry_cache = {}

    for _norm_name, _norm in NORMALISERS.items():
        for _page in scorable_pages:
            _cp = chars_df[chars_df.page_id == _page]
            _rp = regions_df[regions_df.page_id == _page].reset_index(drop=True)

            _codes, _uniques = pd.factorize(_cp.ssu_id)
            _ssu_to_int = {s: i for i, s in enumerate(_uniques)}
            _gt_chars = RegionChars(
                tokens=np.array([_norm(c) for c in _cp.char_text], dtype=object),
                xs=_cp.cx.to_numpy(np.intp),
                ys=_cp.cy.to_numpy(np.intp),
                region_ids=_codes.astype(np.intp),
            )

            if _page not in _geometry_cache:
                _page_w, _page_h = int(_rp.page_w.iloc[0]), int(_rp.page_h.iloc[0])
                _rle_w, _rle_h = int(_rp.rle_w.iloc[0]), int(_rp.rle_h.iloc[0])
                _mx, _my = char_to_mask_coords(
                    _gt_chars.xs, _gt_chars.ys, _page_w, _page_h, _rle_w, _rle_h
                )
                _geometry_cache[_page] = {
                    "dilated": pixels_from_masks(
                        _gt_chars.xs,
                        _gt_chars.ys,
                        _mx,
                        _my,
                        [(r.pred_id, decode_region_mask(r)) for r in _rp.itertuples()],
                    ),
                    "nodilate": pixels_from_masks(
                        _gt_chars.xs, _gt_chars.ys, _mx, _my, raw_masks[_page]
                    ),
                    "bbox": bbox_array(_rp),
                }
            _geom = _geometry_cache[_page]

            # S*: OCR on GT regions, keyed by the same SSU integer codes.
            _gp = gt_ocr_df[gt_ocr_df.page_id == _page]
            _pred_gt_ocr = {
                _ssu_to_int[r.ssu_id]: join_texts([r.ocr_text], _norm)
                for r in _gp.itertuples()
                if r.ssu_id in _ssu_to_int and isinstance(r.ocr_text, str)
            }

            _Q = Counter(_gt_chars.tokens.tolist())
            _R_mask, _ = build_R_spatial(_gt_chars, _geom["dilated"])
            _R_nodil, _ = build_R_spatial(_gt_chars, _geom["nodilate"])
            _R_bbox, _ = build_R_spatial(_gt_chars, _geom["bbox"])

            for _pass_name, _pass_df in ocr_passes.items():
                _pp = _pass_df[_pass_df.page_id == _page]
                _pred_parse_ocr = {
                    int(r.pred_id): join_texts([r.text], _norm)
                    for r in _pp.itertuples()
                    if isinstance(r.text, str)
                }

                _sp = spacer_decomp_spatial(
                    _gt_chars, _geom["dilated"], _pred_gt_ocr, _pred_parse_ocr
                )
                _records.append(
                    {
                        "normalisation": _norm_name,
                        "ocr_pass": _pass_name,
                        "page": _page,
                        "n_regions": len(_rp),
                        "n_gt_chars": sum(_Q.values()),
                        "n_pred_chars": sum(len(t) for t in _pred_parse_ocr.values()),
                        "capture_ratio_mask": sum(_R_mask.values()) / max(1, sum(_Q.values())),
                        "capture_ratio_nodilate": sum(_R_nodil.values()) / max(1, sum(_Q.values())),
                        "capture_ratio_bbox": sum(_R_bbox.values()) / max(1, sum(_Q.values())),
                        "d_pars_macro": _sp.d_pars_macro,
                        "d_ocr_macro": _sp.d_ocr_macro,
                        "d_int_macro": _sp.d_int_macro,
                        "d_total_macro": _sp.d_total_macro,
                        "d_ocr_micro": _sp.d_ocr_micro,
                        "d_int_micro": _sp.d_int_micro,
                        "d_total_micro": _sp.d_total_micro,
                        # Geometry sensitivity: same parser, different region shape.
                        "d_pars_macro_nodilate": spacer(_Q, _R_nodil),
                        "d_pars_macro_bbox": spacer(_Q, _R_bbox),
                    }
                )

    decomp_df = pd.DataFrame(_records)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    decomp_df.to_parquet(OUT_PATH, index=False)
    print(f"{len(decomp_df)} rows -> {OUT_PATH}")
    return (decomp_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary — SpACER components over the benchmark

    One row per normalisation × OCR pass. `pars` depends only on the parser, so
    it repeats down each column pair; `ocr` depends only on olmOCR-on-GT-regions,
    so it too is constant across passes. `int` and `total` are what the resample
    moves.

    **Micro unless marked.** Micro sums the deletion term per predicted box, so a
    box that lost text is not cancelled by a box that over-generated; macro takes
    it once at page level. The benchmark has box-paired ground truth, which is the
    condition micro requires, so it is the number to quote. The macro columns are
    kept because `d_pars` exists only in that form and the cross-model comparison
    below is macro throughout. The gap between the two is what page-level pooling
    was hiding — on the median page, most of `total`.

    **Mean and median tell different stories, and the gap is the point.** A
    handful of pages where the greedy decode collapsed carry the mean; the median
    page barely notices them. The router is aimed at exactly those pages, so
    hybrid moves the mean by several-fold and the median hardly at all. Read the
    mean as "what the corpus costs", the median as "what a typical page costs".
    """)
    return


@app.cell
def _(decomp_df):
    """Page mean, per normalisation x OCR pass.

    Micro is the headline: `D` is summed per predicted box rather than taken at
    page level, so a box that dropped text is no longer offset by a box that
    over-generated. It needs box-paired ground truth, which this benchmark has.
    Macro is kept alongside because it is the only form `d_pars` has and the form
    the SpACER paper's cross-model table uses.

    Neither form escapes cancellation entirely — `E_hat` is computed on the
    pooled counters in both, so a character deleted in one box and inserted in
    another still cancels there.
    """
    # The normalisation every reported number is taken from. `plain` strips the
    # markdown olmOCR was instructed to emit, which the GT character stream has
    # no equivalent of, so formatting is not charged as misreading. Pinned here
    # so the tables and the diagnostics below cannot drift apart.
    NORM = "plain"

    SPACER = {
        "d_pars_macro": "pars",
        "d_ocr_micro": "ocr",
        "d_int_micro": "int",
        "d_total_micro": "total",
        "d_ocr_macro": "ocr (macro)",
        "d_int_macro": "int (macro)",
        "d_total_macro": "total (macro)",
    }
    _grouped = decomp_df.groupby(["normalisation", "ocr_pass"])[list(SPACER)]

    spacer_mean = _grouped.mean().rename(columns=SPACER).loc[["plain", "verbatim"]].round(4)
    spacer_median = _grouped.median().rename(columns=SPACER).loc[["plain", "verbatim"]].round(4)

    spacer_mean.reset_index()
    return NORM, SPACER, spacer_mean, spacer_median


@app.cell
def _(spacer_median):
    """Page median, same layout."""
    spacer_median.reset_index()
    return


@app.cell
def _(NORM, spacer_mean, spacer_median):
    """The two paper tables, in LaTeX, off the live numbers.

    Micro throughout except `pars`, which has no micro form. The normalisation
    is `NORM` and is deliberately not surfaced in the captions — the two differ
    by under 1e-3 and it is a calculation detail, recoverable from this notebook.
    """
    _COLS = ["pars", "ocr", "int", "total"]

    def _latex_table(table, caption, label):
        _body = "\n".join(
            f"        {_pass:<6} & "
            + " & ".join(f"{v:.4f}" for v in table.loc[(NORM, _pass), _COLS])
            + r" \\"
            for _pass in ("cold", "hybrid")
        )
        return "\n".join(
            [
                r"\begin{table}[htbp]",
                r"    \centering",
                r"    \begin{tabular}{l" + "c" * len(_COLS) + "}",
                r"        \toprule",
                "        Type & " + " & ".join(_COLS) + r" \\",
                r"        \midrule",
                _body,
                r"        \bottomrule",
                r"    \end{tabular}",
                rf"    \caption{{{caption}}}",
                rf"    \label{{{label}}}",
                r"\end{table}",
            ]
        )

    print(_latex_table(spacer_mean, "Mean per-page SpACER decomposition", "tab:mean-spacer"))
    print()
    print(_latex_table(spacer_median, "Median per-page SpACER decomposition", "tab:median-spacer"))
    return


@app.cell
def _(SPACER, decomp_df):
    """Character-weighted mean.

    Pages differ in length by ~2x, so the unweighted page mean is not the corpus
    rate. The page mean matches how the SpACER paper aggregates; this is what the
    corpus actually experiences.
    """
    _w = decomp_df.n_gt_chars
    _keys = [decomp_df.normalisation, decomp_df.ocr_pass]

    spacer_charweighted = (
        decomp_df[list(SPACER)]
        .mul(_w, axis=0)
        .groupby(_keys)
        .sum()
        .div(_w.groupby(_keys).sum(), axis=0)
        .rename(columns=SPACER)
        .loc[["verbatim", "plain"]]
        .round(4)
    )
    spacer_charweighted.reset_index()
    return


@app.cell
def _(NORM, decomp_df):
    """Geometry sensitivity: same parser, same pages, different region shape.

    `nodilate` is the raw masks, `bbox` is the masks reduced to bounding boxes —
    the geometry every other parsing model in the SpACER comparison uses. The
    spread across the three is what the region shape is worth. Capture ratio
    below 1 is characters lost, above 1 is characters claimed twice.
    """
    geometry_df = (
        decomp_df[decomp_df.normalisation == NORM]
        .drop_duplicates("page")[
            [
                "capture_ratio_mask",
                "capture_ratio_nodilate",
                "capture_ratio_bbox",
                "d_pars_macro",
                "d_pars_macro_nodilate",
                "d_pars_macro_bbox",
            ]
        ]
        .agg(["mean", "median"])
        .round(4)
    )
    geometry_df
    return


@app.cell(hide_code=True)
def _(NORM, decomp_df, mo, np, plt):
    def _plot():
        _d = decomp_df[
            (decomp_df.normalisation == NORM) & (decomp_df.ocr_pass == "hybrid")
        ]
        # pars has no micro form; the other three are shown micro, as reported.
        _cols = {
            "d_pars_macro": "pars*",
            "d_ocr_micro": "ocr",
            "d_int_micro": "int",
            "d_total_micro": "total",
        }

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

        axes[0].boxplot([_d[c].dropna() for c in _cols], tick_labels=list(_cols.values()))
        axes[0].set_title("Component distribution across pages (* macro)")
        axes[0].set_ylabel("SpACER (micro)")
        axes[0].grid(axis="y", alpha=0.3)

        for _ratio, _err, _label, _marker in [
            ("capture_ratio_mask", "d_pars_macro", "mask (dilated)", "o"),
            ("capture_ratio_nodilate", "d_pars_macro_nodilate", "mask (raw)", "s"),
            ("capture_ratio_bbox", "d_pars_macro_bbox", "bbox", "^"),
        ]:
            axes[1].scatter(_d[_ratio], _d[_err], s=18, marker=_marker, label=_label, alpha=0.75)
        axes[1].axvline(1.0, color="k", lw=0.8, ls="--")
        axes[1].set_xlabel("captured / GT characters")
        axes[1].set_ylabel("d_pars (macro)")
        axes[1].set_title("Parsing error vs character capture")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)

        _order = _d.sort_values("d_pars_macro", ascending=False)
        _idx = np.arange(len(_order))
        axes[2].bar(_idx, _order.d_pars_macro, label="mask (dilated)")
        axes[2].plot(
            _idx, _order.d_pars_macro_bbox, color="C1", lw=1, marker=".", ms=3, label="bbox"
        )
        axes[2].plot(
            _idx, _order.d_pars_macro_nodilate, color="C2", lw=1, marker=".", ms=3, label="mask (raw)"
        )
        axes[2].set_xlabel("pages, worst parsing first")
        axes[2].set_ylabel("d_pars (macro)")
        axes[2].set_title("Per-page parsing error")
        axes[2].legend(fontsize=8)
        axes[2].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        return fig

    mo.vstack([mo.md("### Where the error sits"), _plot()])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hybrid routing — does the resample pay for itself?

    Production does not ship the greedy decode. A random forest scores every cold
    output on four GT-free text features and the worst ~10% are re-run at
    temperature 1, on the theory that a collapsed greedy decode is recoverable by
    resampling. The `cold` and `hybrid` rows above are that decision, measured.

    **Read the benefit as an upper bound.** The router was fitted on 425
    ground-truth crops drawn from these same 50 pages. The regions differ — GT SSUs
    there, predicted masks here — and the labels came from self-consistency rather
    than from the ground-truth text, so this is not label leakage. But the page
    content is the same content, and a router evaluated on the pages it was fitted
    over will flatter itself relative to the other 6,300 pages of the corpus.
    """)
    return


@app.cell
def _(regions_df, routing_df):
    """What the router selected, by region label."""
    routing_counts = (
        routing_df[routing_df.selected]
        .merge(regions_df[["custom_id", "label"]], on="custom_id", how="left")
        .label.value_counts()
        .rename("selected")
        .to_frame()
        .join(regions_df.label.value_counts().rename("regions"))
        .assign(share=lambda d: (d.selected / d.regions).round(3))
    )
    routing_counts.loc["ALL"] = [
        int(routing_df.selected.sum()),
        len(routing_df),
        round(routing_df.selected.mean(), 3),
    ]
    routing_counts
    return


@app.cell
def _(NORM, decomp_df):
    """Per-page effect of the resample on end-to-end error, worst-helped first.

    Micro `d_total`, so a region that dropped text is not offset by a region that
    over-generated. Resampling is stochastic, so individual pages getting worse is
    expected; the question is whether the aggregate moves.
    """
    hybrid_delta = (
        decomp_df[decomp_df.normalisation == NORM]
        .pivot(index="page", columns="ocr_pass", values="d_total_micro")
        .assign(delta=lambda d: d.hybrid - d.cold)
        .sort_values("delta")
        .round(4)
    )
    hybrid_delta.reset_index()
    return (hybrid_delta,)


@app.cell
def _(hybrid_delta, pd):
    """Aggregate of the same thing."""
    hybrid_effect = pd.DataFrame(
        {
            "pages improved": [int((hybrid_delta.delta < 0).sum())],
            "pages worse": [int((hybrid_delta.delta > 0).sum())],
            "pages unchanged": [int((hybrid_delta.delta == 0).sum())],
            "mean delta": [hybrid_delta.delta.mean().round(4)],
            "median delta": [hybrid_delta.delta.median().round(4)],
        }
    )
    hybrid_effect
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## COTe — the layout view of the same predictions

    SpACER's `d_pars` measures parsing failure *in characters*; COTe measures it
    *in pixels*. They answer different questions and disagree in informative ways:
    a mask can cover a column's whitespace generously (hurting Excess) while
    capturing every character (leaving `d_pars` untouched). Computed on the same
    500-px evaluation canvas the SpACER paper uses, so the numbers are directly
    comparable to the published parsing-model table.
    """)
    return


@app.cell
def _(
    Image,
    boxes_to_gt_ssu_map,
    compute_canvas,
    cote_score,
    decode_region_mask,
    gt_ssu_df,
    np,
    pd,
    regions_df,
    scorable_pages,
):
    _MAX_DIM = 500

    _gt = gt_ssu_df.copy()
    _gt["ssu_int"] = pd.factorize(_gt.ssu_id)[0] + 1  # 0 is reserved for background

    _rows = []
    for _page in scorable_pages:
        _gp = _gt[_gt.page_id == _page]
        if _gp.empty:
            continue
        _orig_w, _orig_h = int(_gp.image_width.iloc[0]), int(_gp.image_height.iloc[0])
        _eval_w, _eval_h = compute_canvas(_orig_w, _orig_h, max_dim=_MAX_DIM)
        _ssu_map = boxes_to_gt_ssu_map(
            _gp.to_dict("records"), _orig_w, _orig_h, _eval_w, _eval_h, ssu_id_key="ssu_int"
        )

        _preds = [
            np.array(
                Image.fromarray(decode_region_mask(_r).astype(np.uint8) * 255).resize(
                    (_eval_w, _eval_h), Image.NEAREST
                )
            ).astype(bool)
            for _r in regions_df[regions_df.page_id == _page].itertuples()
        ]
        _cote, _C, _O, _T, _E = cote_score(_ssu_map, _preds)
        _rows.append(
            {"page": _page, "cote": _cote, "coverage": _C, "overlap": _O, "trespass": _T, "excess": _E}
        )

    cote_df = pd.DataFrame(_rows)
    return (cote_df,)


@app.cell
def _(NORM, cote_df, decomp_df):
    """COTe over pages, and how each component tracks SpACER's parsing error.

    The last row is the per-page correlation with `d_pars_macro` — pixel-level
    layout error against character-level parsing error.
    """
    _cols = ["cote", "coverage", "overlap", "trespass", "excess"]
    _joined = cote_df.merge(
        decomp_df[decomp_df.normalisation == NORM].drop_duplicates("page")[
            ["page", "d_pars_macro"]
        ],
        on="page",
    )

    cote_summary = cote_df[_cols].agg(["mean", "median"]).round(3)
    cote_summary.loc["corr with d_pars"] = _joined[_cols].corrwith(_joined.d_pars_macro).round(3)
    cote_summary
    return


if __name__ == "__main__":
    app.run()
