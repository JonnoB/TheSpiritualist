# Runs in the project venv, like mote_mask2former.py:
#
#     marimo edit notebooks/gt_quality_examples.py

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # When the ground truth is the error

    The Spiritualist ground truth was transcribed in Transkribus and corrected by
    hand, but some transcription errors survived, and the Transkribus line boxes
    tend to reach too far left. Both make a correct model look wrong:

    - **OCR.** A model that reads the crop correctly is charged for every GT typo,
      every line the transcriber skipped, and every fragment of the neighbouring
      column that a too-wide box lets into the crop.
    - **Parsing.** A layout model that stops at the real column edge is charged
      with *trespass* wherever the neighbouring GT box has been drawn over it.

    Nothing here corrects the ground truth. The aim is to find a handful of clear
    examples of how hard it is to build an exact reference.

    **How the OCR examples are found.** Each GT paragraph crop was read 20 times
    at T=1 by each of olmOCR-2, LightOnOCR-2 and DeepSeek-OCR-2. Two numbers
    describe each crop and model:

    - *disagreement*: mean SpACER between pairs of the 20 samples (symmetrised,
      since SpACER normalises by its reference). Needs no ground truth.
    - *error*: SpACER of the medoid sample against the ground truth.

    Low disagreement with high error means the model reads the crop the same way
    every time and the GT says otherwise. That is either a systematic model error
    or a GT error. When three independently trained models also agree with each
    other (low *cross-model* disagreement between their medoids), a GT error is
    the more likely explanation, though every candidate still needs checking
    against the image.
    """)
    return


@app.cell
def _():
    import difflib
    import html
    import json
    import sys
    from functools import cache
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.patches import Rectangle
    from PIL import Image
    from pycocotools import mask as mask_utils
    from rapidfuzz.distance import Levenshtein

    from mote_error.adapters import boxes_to_gt_ssu_map
    from mote_error.ocr import spacer, text_to_counter
    from mote_error.types import MaskInstance
    from mote_error.visualisation import MOTE_COLORS, compute_mote_masks

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    # Scoring normalisation, repetition feature and raw-batch reader are imported
    # from the pipeline, so scores match every other analysis.
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
    from build_results import load_results
    from features import gt_free_feats
    from normalise import NORMALISATION, normalise

    return (
        Image,
        Levenshtein,
        MOTE_COLORS,
        MaskInstance,
        NORMALISATION,
        PROJECT_ROOT,
        Rectangle,
        boxes_to_gt_ssu_map,
        cache,
        compute_mote_masks,
        difflib,
        gt_free_feats,
        html,
        json,
        load_results,
        mask_utils,
        mo,
        normalise,
        np,
        pd,
        plt,
        spacer,
        text_to_counter,
    )


@app.cell
def _(PROJECT_ROOT):
    OCR_ROOT = PROJECT_ROOT / "output" / "ocr_batches"
    GT_DIR = PROJECT_ROOT / "data" / "gt_paragraphs"
    IMAGE_DIR = PROJECT_ROOT / "data" / "spiritualist_images_original"
    FIG_DIR = PROJECT_ROOT / "data" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Same model order, colours and markers as selfconsistency_medoid_selection.py.
    MODELS = {
        "olmOCR-2": ("olmocr", "#2a78d6", "o"),
        "LightOnOCR-2": ("lightonocr", "#eb6834", "s"),
        "DeepSeek-OCR-2": ("deepseek-ocr", "#1baf7a", "D"),
    }
    FLOOR = 1e-4  # zero scores are drawn here on the log axes
    return FIG_DIR, FLOOR, GT_DIR, IMAGE_DIR, MODELS, OCR_ROOT


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. OCR: disagreement against error

    300 DPI is the default because the models read best there, so what remains
    of the error is more likely to be the reference's.
    """)
    return


@app.cell
def _(mo):
    dpi_sel = mo.ui.dropdown(["100", "120", "140", "160", "200", "240", "300"], value="300", label="DPI")
    dpi_sel
    return (dpi_sel,)


@app.cell
def _(GT_DIR, PROJECT_ROOT, dpi_sel, normalise, pd):
    DPI = int(dpi_sel.value)
    gt = pd.read_csv(GT_DIR / "manifest.csv")
    gt = gt[gt.dpi == DPI].rename(columns={"custom_id": "crop_id"})
    gt["gn"] = gt.gt_text.map(normalise)
    # Native-page geometry of each crop, and the Transkribus line boxes it was
    # built from (line_ids index rows of gt_line_boxes.csv).
    paras = pd.read_csv(GT_DIR / "paragraphs.csv")
    paras["crop_id"] = (
        paras.page_id + "_" + paras.ssu_id + "_p" + paras.para.map("{:02d}".format) + f"_dpi{DPI}"
    )
    gt = gt.merge(paras[["crop_id", "x0", "y0", "x1", "y1", "line_height", "line_ids"]], on="crop_id")
    lines = pd.read_csv(PROJECT_ROOT / "data" / "gt_line_boxes.csv")
    return DPI, gt, lines


@app.cell
def _(
    NORMALISATION,
    OCR_ROOT,
    gt,
    gt_free_feats,
    load_results,
    normalise,
    np,
    pd,
    spacer,
    text_to_counter,
):
    def read_t1(run_dir):
        """Every sample of a T=1 run, scored against the GT; sorted for the cache."""
        r = (
            pd.DataFrame.from_dict(load_results(OCR_ROOT / run_dir / "raw"), orient="index")
            .rename_axis("custom_id")
            .reset_index()
        )
        r["crop_id"] = r.custom_id.str.split("__s").str[0]
        r["sample"] = r.custom_id.str.extract(r"__s(\d+)$")[0].astype(int)
        r["ocr_text"] = r.ocr_text.fillna("").astype(str)
        r = r.merge(gt[["crop_id", "gn"]], on="crop_id")
        r["on"] = r.ocr_text.map(normalise)
        r["spacer"] = [spacer(text_to_counter(g), text_to_counter(o)) for g, o in zip(r.gn, r.on)]
        return r.sort_values(["crop_id", "sample"]).reset_index(drop=True)

    def pairwise(run_dir, g):
        """(crop_ids, P[c,a,b]) for one run, in the same pairwise_mote.npz cache
        selfconsistency_medoid_selection.py reads and writes, so either notebook
        can reuse the other's work."""
        cache_path = OCR_ROOT / run_dir / "pairwise_mote.npz"
        if cache_path.exists():
            c = np.load(cache_path, allow_pickle=True)
            if "normalisation" in c and str(c["normalisation"]) == NORMALISATION:
                return list(c["crop_ids"]), c["P"]
        # Crops with a short sample set (failed requests) are dropped, as in the
        # medoid notebook, so the arrays stay rectangular.
        n = int(g.groupby("crop_id")["sample"].nunique().max())
        g = g.groupby("crop_id").filter(lambda x: len(x) == n)
        crop_ids = list(dict.fromkeys(g.crop_id))
        P = np.zeros((len(crop_ids), n, n))
        for ci, (_, gg) in enumerate(g.groupby("crop_id", sort=False)):
            cs = [text_to_counter(t) for t in gg.on]
            for a in range(n):
                for b in range(a + 1, n):
                    P[ci, a, b] = spacer(cs[a], cs[b])
                    P[ci, b, a] = spacer(cs[b], cs[a])
        G = g.spacer.values.reshape(len(crop_ids), n)
        crep = np.array([gt_free_feats(t)[2] for t in g.ocr_text]).reshape(len(crop_ids), n)
        np.savez(
            cache_path, P=P, G=G, crep=crep, crop_ids=np.array(crop_ids, dtype=object), normalisation=NORMALISATION
        )
        return crop_ids, P

    return pairwise, read_t1


@app.cell
def _(DPI, MODELS, OCR_ROOT, mo, pairwise, pd, read_t1):
    # One row per (model, crop): within-model disagreement and the medoid's error.
    _frames = []
    for _model, (_preset, _, _) in mo.status.progress_bar(list(MODELS.items()), title="T=1 runs"):
        _run = f"sc_{_preset}_{DPI}_t1"
        if not (OCR_ROOT / _run / "raw").exists():
            continue
        _g = read_t1(_run)
        _ids, _P = pairwise(_run, _g)
        _n = _P.shape[1]
        _S = (_P + _P.transpose(0, 2, 1)) / 2
        _med = _S.sum(2).argmin(1)
        _by = _g.set_index(["crop_id", "sample"])
        _frames.append(
            pd.DataFrame(
                {
                    "model": _model,
                    "crop_id": _ids,
                    "disagreement": _S.sum((1, 2)) / (_n * (_n - 1)),
                    "medoid": _med,
                    "samples": _n,
                }
            ).assign(
                error=lambda d: [_by.spacer[c, m] for c, m in zip(d.crop_id, d.medoid)],
                text=lambda d: [_by.ocr_text[c, m] for c, m in zip(d.crop_id, d.medoid)],
                norm=lambda d: [_by.on[c, m] for c, m in zip(d.crop_id, d.medoid)],
            )
        )
    per_model = pd.concat(_frames, ignore_index=True)
    mo.md(
        f"{per_model.crop_id.nunique()} crops at {DPI} DPI, "
        f"{per_model.model.nunique()} models, {per_model.samples.max()} samples each."
    )
    return (per_model,)


@app.cell
def _(
    Levenshtein,
    basis,
    basis_models,
    gt,
    np,
    pd,
    per_model,
    spacer,
    text_to_counter,
):
    def sym(a, b):
        ca, cb = text_to_counter(a), text_to_counter(b)
        return (spacer(ca, cb) + spacer(cb, ca)) / 2

    # With one model the "consensus" is simply that model's medoid, and there is
    # no cross-model disagreement.
    _rows = []
    for _cid, _g in per_model[per_model.model.isin(basis_models(basis.value))].groupby("crop_id"):
        _t = list(_g.norm)
        _D = np.array([[sym(a, b) if i != j else 0.0 for j, b in enumerate(_t)] for i, a in enumerate(_t)])
        _k = len(_t)
        # The consensus reading is the medoid of the model medoids.
        _c = int(_D.sum(1).argmin())
        _rows.append(
            {
                "crop_id": _cid,
                "max_disagreement": _g.disagreement.max(),
                "cross_model": _D.sum() / (_k * (_k - 1)) if _k > 1 else np.nan,
                "min_error": _g.error.min(),
                "max_error": _g.error.max(),
                "consensus_model": _g.model.iloc[_c],
                "consensus": _t[_c],
                "consensus_raw": _g.text.iloc[_c],
                "n_models": _k,
            }
        )
    crops = pd.DataFrame(_rows).merge(gt[["crop_id", "page_id", "gn", "gt_text", "crop_path"]], on="crop_id")
    crops["gt_chars"] = crops.gn.str.len()

    # Character edits from the GT to the consensus reading. "inserted" is text
    # the models read that the GT lacks (a skipped line, or neighbouring-column
    # text let in by a wide box); "deleted" is GT text no model reads (text
    # outside the crop, or a GT addition); "substituted" is mostly typos.
    def edit_counts(a, b):
        ops = Levenshtein.editops(a, b)
        return {k: sum(o.tag == t for o in ops) for k, t in
                [("inserted", "insert"), ("deleted", "delete"), ("substituted", "replace")]}

    crops = crops.join(pd.DataFrame([edit_counts(a, b) for a, b in zip(crops.gn, crops.consensus)]))
    crops["dominant"] = crops[["inserted", "deleted", "substituted"]].idxmax(axis=1)
    return (crops,)


@app.cell
def _(MODELS, mo):
    ALL_MODELS = "all three (consensus)"
    # olmOCR-2 is the production model, so it is the default basis.
    basis = mo.ui.dropdown([*MODELS, ALL_MODELS], value="olmOCR-2", label="model(s)")
    dis_thr = mo.ui.number(0.0, 1.0, step=0.005, value=0.02, label="low disagreement: below")
    err_thr = mo.ui.number(0.0, 1.0, step=0.005, value=0.02, label="high error: above")
    min_chars = mo.ui.number(0, 500, step=10, value=50, label="min GT characters")

    def basis_models(value):
        return list(MODELS) if value == ALL_MODELS else [value]

    mo.hstack([basis, dis_thr, err_thr, min_chars], justify="start", gap=2)
    return basis, basis_models, dis_thr, err_thr, min_chars


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One panel per selected model, one point per crop. The shaded quadrant (consistent
    reading, high error against the GT) is where GT errors should collect.
    Counts in each corner are that quadrant's crops. Short crops (headings,
    dates, sign-offs) are left out, since one character there is a large error.
    """)
    return


@app.cell
def _(
    DPI,
    FIG_DIR,
    FLOOR,
    MODELS,
    Rectangle,
    basis,
    basis_models,
    dis_thr,
    err_thr,
    gt,
    min_chars,
    np,
    per_model,
    plt,
):
    _long = set(gt.crop_id[gt.gn.str.len() >= min_chars.value])
    _d = per_model[per_model.crop_id.isin(_long)]
    _models = [m for m in basis_models(basis.value) if m in set(_d.model)]
    _fig, _axes = plt.subplots(1, len(_models), figsize=(5 * len(_models), 4.6), sharex=True, sharey=True)
    _axes = np.atleast_1d(_axes)
    # Limits leave room below and left of the zero floor for the quadrant counts.
    _lo, _xhi, _yhi = FLOOR / 10, 20, 3
    for _ax, _m in zip(_axes, _models):
        _g = _d[_d.model == _m]
        _x, _y = _g.disagreement.clip(lower=FLOOR), _g.error.clip(lower=FLOOR)
        _ax.add_patch(Rectangle((_lo, err_thr.value), dis_thr.value - _lo, _yhi - err_thr.value,
                                color="0.85", zorder=0, lw=0))
        _, _col, _mk = MODELS[_m]
        _ax.scatter(_x, _y, s=10, color=_col, marker=_mk, alpha=0.45, lw=0)
        _ax.axvline(dis_thr.value, color="0.4", lw=0.8, ls="--")
        _ax.axhline(err_thr.value, color="0.4", lw=0.8, ls="--")
        _ax.set_xscale("log")
        _ax.set_yscale("log")
        _ax.set_xlim(_lo, _xhi)
        _ax.set_ylim(_lo, _yhi)
        _lowd, _hie = _g.disagreement < dis_thr.value, _g.error > err_thr.value
        for _n, (_tx, _ty, _ha, _va) in zip(
            [(_lowd & _hie).sum(), (~_lowd & _hie).sum(), (_lowd & ~_hie).sum(), (~_lowd & ~_hie).sum()],
            [(0.03, 0.97, "left", "top"), (0.97, 0.97, "right", "top"),
             (0.03, 0.03, "left", "bottom"), (0.97, 0.03, "right", "bottom")],
        ):
            _ax.text(_tx, _ty, f"{_n}", transform=_ax.transAxes, ha=_ha, va=_va, fontsize=10, color="0.2")
        _ax.set_title(_m, fontsize=11)
        _ax.set_xlabel("disagreement between T=1 samples (SpACER)")
        _ax.grid(color="0.92", lw=0.6)
        _ax.set_axisbelow(True)
        for _s in ("top", "right"):
            _ax.spines[_s].set_visible(False)
    _axes[0].set_ylabel("medoid error against GT (SpACER)")
    _fig.suptitle(f"GT paragraph crops at {DPI} DPI, k=20 samples at T=1 (zeros drawn at {FLOOR:g})", fontsize=11)
    _fig.tight_layout()
    _tag = "all" if len(_models) > 1 else MODELS[_models[0]][0]
    _fig.savefig(FIG_DIR / f"gt_quality_quadrants_{_tag}_{DPI}.png", dpi=300, bbox_inches="tight")
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Candidates: consistent readings far from the GT

    A crop is a candidate when, for every selected model, disagreement is below
    the threshold and error above it. With all three models, their medoids must
    also agree with each other (cross-model disagreement below the same
    threshold). `dominant` is the commonest edit from the GT to the reading
    (the medoid, or with all three the medoid of medoids). Select a row to view it.
    """)
    return


@app.cell
def _(crops, dis_thr, err_thr, min_chars, mo):
    candidates = crops[
        (crops.n_models == crops.n_models.max())
        & (crops.max_disagreement < dis_thr.value)
        & (crops.cross_model.fillna(0) < dis_thr.value)
        & (crops.min_error > err_thr.value)
        & (crops.gt_chars >= min_chars.value)
    ].sort_values("min_error", ascending=False)
    cand_table = mo.ui.table(
        candidates[["crop_id", "min_error", "max_disagreement", "cross_model", "gt_chars",
                    "inserted", "deleted", "substituted", "dominant"]].round(4),
        selection="single",
        page_size=15,
    )
    mo.vstack([
        mo.md(f"**{len(candidates)}** candidates of {int((crops.gt_chars >= min_chars.value).sum())} crops."),
        cand_table,
    ])
    return cand_table, candidates


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    example is 134

    240 dpi

    8 are model reads line above
    1 is double text
    1 is gt outside of crop

    300dpi

    1. gt error double the text
    2. double the text
    3. model reads line above
    4. model reads line above
    5. model reads line above
    6. model reads line above
    7. model reads line above - same text as previous
    8.  model reads line above - same text as previous
    9. model reads line above/line wasn't read by transkribus
    10. line wasn't read by transkribus
    """)
    return


@app.cell(hide_code=True)
def _(difflib, html):
    def word_diff(gt_text, ocr_text):
        """HTML diff: GT-only text struck through in red, model-only text in
        green. Both sides are the scoring-normalised text.

        Words are aligned first; a replaced run of words is then diffed by
        character, so a spacing difference such as GT '" to' against model
        '"to' shows as one red ␣ rather than two whole words swapped. SpACER
        counts spaces, so those marks are real (if trivial) error."""

        def mark(tag, s):
            s = html.escape(s).replace(" ", "␣")
            if tag == "del":
                return f"<del style='background:#f6d4d0;color:#8a1c12'>{s}</del>"
            return f"<ins style='background:#d3eedd;color:#145a32;text-decoration:none'>{s}</ins>"

        a, b = gt_text.split(), ocr_text.split()
        out = []
        for tag, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            sa, sb = " ".join(a[i0:i1]), " ".join(b[j0:j1])
            if tag == "equal":
                out.append(html.escape(sa))
            elif tag == "replace":
                chars = []
                for t, p0, p1, q0, q1 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
                    if t == "equal":
                        chars.append(html.escape(sa[p0:p1]))
                        continue
                    if p1 > p0:
                        chars.append(mark("del", sa[p0:p1]))
                    if q1 > q0:
                        chars.append(mark("ins", sb[q0:q1]))
                out.append("".join(chars))
            elif tag == "delete":
                out.append(mark("del", sa))
            else:
                out.append(mark("ins", sb))
        return "<div style='line-height:1.7;font-family:serif'>" + " ".join(out) + "</div>"

    return (word_diff,)


@app.cell(hide_code=True)
def _(IMAGE_DIR, Image, Rectangle, lines, plt):
    def crop_context(row, margin=0.25):
        """The crop's place on the page: crop box (black), the Transkribus line
        boxes it was built from (red), and `margin` × half the crop width of
        context on each side, so the neighbouring columns are visible."""
        img = Image.open(IMAGE_DIR / f"{row.page_id}.jpg").convert("L")
        w = row.x1 - row.x0
        cx0, cx1 = max(0, row.x0 - margin * w * 0.5), min(img.width, row.x1 + margin * w * 0.5)
        cy0, cy1 = max(0, row.y0 - 2 * row.line_height), min(img.height, row.y1 + 2 * row.line_height)
        fig, ax = plt.subplots(figsize=(9, 9 * (cy1 - cy0) / (cx1 - cx0)))
        ax.imshow(img.crop((int(cx0), int(cy0), int(cx1), int(cy1))), cmap="gray",
                  extent=(cx0, cx1, cy1, cy0))
        for _, ln in lines.loc[[int(i) for i in str(row.line_ids).split(";")]].iterrows():
            ax.add_patch(Rectangle((ln.x, ln.y), ln.width, ln.height, fill=False, ec="#d03b2a", lw=2))
        ax.add_patch(Rectangle((row.x0, row.y0), w, row.y1 - row.y0, fill=False, ec="black", lw=2, ls="--"))
        ax.set_axis_off()
        fig.tight_layout()
        plt.close(fig)
        return fig

    return (crop_context,)


@app.cell
def _(
    PROJECT_ROOT,
    cand_table,
    candidates,
    crop_context,
    gt,
    mo,
    per_model,
    word_diff,
):
    if candidates.empty:
        _out = mo.md("No candidates at these thresholds.")
    else:
        _sel = cand_table.value
        _r = (_sel if len(_sel) else candidates).iloc[0]
        _row = candidates.set_index("crop_id").loc[_r.crop_id]
        _geo = gt.set_index("crop_id").loc[_r.crop_id]
        _pm = per_model[per_model.crop_id == _r.crop_id].set_index("model")
        _out = mo.vstack([
            mo.md(f"### `{_r.crop_id}`  \nmin error {_row.min_error:.3f}, "
                  f"cross-model {_row.cross_model:.4f}, consensus from {_row.consensus_model}"),
            mo.hstack([
                mo.vstack([mo.md("**Crop sent to the models**"),
                           mo.image(PROJECT_ROOT / _row.crop_path, width=520)]),
                mo.vstack([mo.md("**On the page** (dashed: crop; red: Transkribus line boxes)"),
                           crop_context(_geo)]),
            ], widths=[1, 1.4], align="start"),
            mo.md("**GT → consensus** (normalised; red only in GT, green only in the models' reading)"),
            mo.Html(word_diff(_row.gn, _row.consensus)),
            mo.accordion({
                "Raw texts": mo.vstack(
                    [mo.md(f"**GT**\n\n```\n{_row.gt_text}\n```")]
                    + [mo.md(f"**{m}** (medoid, error {_pm.error[m]:.3f}, "
                             f"disagreement {_pm.disagreement[m]:.4f})\n\n```\n{_pm.text[m]}\n```")
                       for m in _pm.index]
                ),
            }),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The consistent-but-wrong quadrant, by edit type

    Over all crops in the candidate set, which kind of edit carries the
    difference. Inserted text points at skipped GT lines or wide boxes,
    substitutions at GT typos, deletions at GT text that is not in the crop.
    """)
    return


@app.cell
def _(candidates, mo):
    _t = candidates.groupby("dominant").agg(
        crops=("crop_id", "size"),
        inserted=("inserted", "sum"),
        deleted=("deleted", "sum"),
        substituted=("substituted", "sum"),
    )
    mo.ui.table(_t.reset_index(), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Parsing: trespass on the left edge of GT regions

    The Mask2Former predictions are scored against the GT SSU regions with MOTe,
    as in `mote_mask2former.py`. If a GT box reaches too far left, a prediction
    that correctly stops at the neighbouring column's right edge lands inside it
    and is counted as **trespass**. So, per GT region, the table splits trespass
    pixels into those in a strip along the region's left edge and those in an
    equal strip along its right edge. A box drawn too wide on the left shows up
    as left-strip trespass with little on the right; the totals across all
    regions show whether the bias is systematic.

    Strip widths are in the 992×1403 model frame (1 px ≈ 2.5 native px).
    """)
    return


@app.cell
def _(mo):
    geometry = mo.ui.radio(["box", "polygon"], value="box", label="GT geometry")
    strip = mo.ui.slider(4, 40, step=2, value=12, label="edge strip (frame px)", show_value=True)
    mo.hstack([geometry, strip], justify="start", gap=2)
    return geometry, strip


@app.cell
def _(
    IMAGE_DIR,
    Image,
    MaskInstance,
    PROJECT_ROOT,
    boxes_to_gt_ssu_map,
    cache,
    json,
    mask_utils,
    np,
    pd,
):
    FRAME_W, FRAME_H = 992, 1403
    gt_regions = pd.read_csv(PROJECT_ROOT / "data/spiritualist_gt_ssu_bboxes.csv")
    gt_regions["ssu_int"] = gt_regions.groupby("page_id")["ssu_id"].transform(lambda s: pd.factorize(s)[0] + 1)
    _mast = pd.read_csv(PROJECT_ROOT / "data/masthead_boxes_corrected.csv").set_index(["page_id", "ssu_id"])
    gt_regions["corrected"] = False
    for (_page, _ssu), _row in _mast.iterrows():
        _i = (gt_regions.page_id == _page) & (gt_regions.ssu_id == _ssu)
        gt_regions.loc[_i, ["x", "y", "width", "height"]] = _row[["x", "y", "width", "height"]].values
        gt_regions.loc[_i, "corrected"] = True

    _path = PROJECT_ROOT / "data/spiritualist_benchmark_predictions.jsonl"
    preds = pd.DataFrame(json.loads(_l) for _l in _path.open() if _l.strip())
    preds["page_id"] = preds.filename.str.rsplit(".", n=1).str[0]
    preds["pred_id"] = preds.groupby("page_id").cumcount()
    parse_pages = sorted(set(gt_regions.page_id) & set(preds.page_id))

    def region_map(page, geom):
        """SSU id map in the model frame, as in mote_mask2former.py."""
        from PIL import ImageDraw

        rows = gt_regions[gt_regions.page_id == page]
        pw, ph = int(rows.image_width.iloc[0]), int(rows.image_height.iloc[0])
        if geom == "box":
            return boxes_to_gt_ssu_map(rows.to_dict("records"), pw, ph, FRAME_W, FRAME_H, ssu_id_key="ssu_int")
        sx, sy = FRAME_W / pw, FRAME_H / ph
        canvas = Image.new("I", (FRAME_W, FRAME_H), 0)
        draw = ImageDraw.Draw(canvas)
        for r in rows.itertuples():
            if r.corrected:
                draw.rectangle([r.x * sx, r.y * sy, (r.x + r.width) * sx, (r.y + r.height) * sy], fill=int(r.ssu_int))
                continue
            pts = [tuple(map(float, p.split(","))) for p in r.polygon_points.split()]
            draw.polygon([(x * sx, y * sy) for x, y in pts], fill=int(r.ssu_int))
        return np.array(canvas, dtype=np.int32)

    @cache
    def page_preds(page):
        # Tables were never transcribed, so every table prediction is excess;
        # dropped as in benchmark_spacer.py and mote_mask2former.py.
        rows = preds[(preds.page_id == page) & (preds["class"] != "table")]
        return [
            MaskInstance(
                mask=mask_utils.decode({"size": r.rle["size"], "counts": r.rle["counts"].encode()}).astype(bool),
                label=r["class"],
                pred_id=int(r.pred_id),
            )
            for _, r in rows.iterrows()
        ]

    @cache
    def page_image_native(page):
        return Image.open(IMAGE_DIR / f"{page}.jpg").convert("L")

    return (
        FRAME_H,
        FRAME_W,
        gt_regions,
        page_image_native,
        page_preds,
        parse_pages,
        region_map,
    )


@app.cell
def _(
    compute_mote_masks,
    geometry,
    gt_regions,
    mo,
    np,
    page_preds,
    parse_pages,
    pd,
    region_map,
    strip,
):
    _w = strip.value
    _names = gt_regions.set_index(["page_id", "ssu_int"]).ssu_id
    _rows = []
    for _page in mo.status.progress_bar(parse_pages, title="MOTe masks"):
        _gt = region_map(_page, geometry.value)
        _m = compute_mote_masks(_gt, page_preds(_page))
        _bad = (_m["trespass"] | _m["overlap_trespass"]) > 0
        for _k in np.unique(_gt[_gt > 0]):
            _reg = _gt == _k
            _ys, _xs = np.nonzero(_reg)
            _x0, _x1 = _xs.min(), _xs.max()
            _t = _bad & _reg
            _cols = np.nonzero(_t)[1]
            _rows.append({
                "page_id": _page,
                "ssu_id": _names[_page, _k],
                "ssu_int": int(_k),
                "region_px": int(_reg.sum()),
                "trespass_px": int(_t.sum()),
                "left_px": int((_cols < _x0 + _w).sum()),
                "right_px": int((_cols > _x1 - _w).sum()),
            })
    region_trespass = pd.DataFrame(_rows)
    region_trespass["left_share"] = region_trespass.left_px / region_trespass.trespass_px.where(region_trespass.trespass_px > 0)
    _tot = region_trespass[["trespass_px", "left_px", "right_px"]].sum()
    mo.md(
        f"Across {len(region_trespass)} GT regions on {len(parse_pages)} pages, "
        f"**{_tot.left_px / _tot.trespass_px:.1%}** of trespass pixels lie in the {_w}px left strip "
        f"and **{_tot.right_px / _tot.trespass_px:.1%}** in the right strip "
        f"({_tot.left_px:,} vs {_tot.right_px:,} px). "
        f"{int((region_trespass.left_px > 2 * region_trespass.right_px).sum())} regions have more than "
        f"twice as much trespass on the left as on the right."
    )
    return (region_trespass,)


@app.cell
def _(mo, region_trespass):
    _t = (
        region_trespass[region_trespass.left_px > 0]
        .sort_values("left_px", ascending=False)
        .round(3)
    )
    region_table = mo.ui.table(_t, selection="single", page_size=12)
    region_table
    return (region_table,)


@app.cell
def _(
    FRAME_H,
    FRAME_W,
    MOTE_COLORS,
    Rectangle,
    compute_mote_masks,
    geometry,
    gt_regions,
    np,
    page_image_native,
    page_preds,
    plt,
    region_map,
    region_table,
    region_trespass,
):
    _sel = region_table.value
    _r = (_sel if len(_sel) else region_trespass.sort_values("left_px", ascending=False)).iloc[0]
    _gt = region_map(_r.page_id, geometry.value)
    _preds = page_preds(_r.page_id)
    _m = compute_mote_masks(_gt, _preds)
    _img = page_image_native(_r.page_id)
    _sx, _sy = _img.width / FRAME_W, _img.height / FRAME_H

    _ys, _xs = np.nonzero(_gt == _r.ssu_int)
    _pad = 40  # frame px of context
    _fx0, _fx1 = max(0, _xs.min() - _pad), min(FRAME_W, _xs.max() + _pad)
    _fy0, _fy1 = max(0, _ys.min() - _pad), min(FRAME_H, _ys.max() + _pad)
    # Tall regions: show the top of the region at a readable scale.
    _fy1 = min(_fy1, _fy0 + int(1.6 * (_fx1 - _fx0)))
    _ext = (_fx0 * _sx, _fx1 * _sx, _fy1 * _sy, _fy0 * _sy)

    _fig, _ax = plt.subplots(figsize=(9, 9 * (_fy1 - _fy0) / (_fx1 - _fx0)))
    _ax.imshow(_img.crop((int(_ext[0]), int(_ext[3]), int(_ext[1]), int(_ext[2]))), cmap="gray", extent=_ext)
    _bad = (_m["trespass"] | _m["overlap_trespass"])[_fy0:_fy1, _fx0:_fx1] > 0
    _rgba = np.zeros((*_bad.shape, 4))
    _rgba[_bad] = MOTE_COLORS["trespass"]
    _ax.imshow(_rgba, extent=_ext, interpolation="nearest")
    # Prediction outlines (blue) and GT region outlines (black: the selected
    # region solid, its neighbours dotted).
    _yy, _xx = np.mgrid[_fy0:_fy1, _fx0:_fx1]
    for _p in _preds:
        _pm = _p.mask[_fy0:_fy1, _fx0:_fx1]
        if _pm.any():
            _ax.contour(_xx * _sx, _yy * _sy, _pm, levels=[0.5], colors="#2a78d6", linewidths=2)
    for _g in gt_regions[gt_regions.page_id == _r.page_id].itertuples():
        _ax.add_patch(Rectangle((_g.x, _g.y), _g.width, _g.height, fill=False, ec="black",
                                lw=2 if _g.ssu_int == _r.ssu_int else 2,
                                ls="-" if _g.ssu_int == _r.ssu_int else ":"))
    _ax.set_xlim(_ext[0], _ext[1])
    _ax.set_ylim(_ext[2], _ext[3])
    _ax.set_axis_off()
    _ax.set_title(f"{_r.page_id} {_r.ssu_id}: trespass red, predictions blue, GT boxes black", fontsize=10)
    _fig.tight_layout()
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Non-words in the ground truth: a floor under every score

    Two unrelated systems read the 49 GT pages: the original NLS text layer, and
    olmOCR-2 in the production dataset (both from the page check in
    `build_calibration_240.py`). A GT word counts as a **GT error** when:

    - neither system produced that word anywhere on the page, and
    - it is not an English word (`wordfreq` Zipf frequency 0).

    Neither rule needs a judgement call, and the hits are classic OCR confusions
    that survived hand correction: *c* for *e*, *fl* for the *fi* ligature, *h*
    for *b*. Any system that reads these words correctly is charged for them.

    This is a **lower bound**. A GT error that happens to spell a real word
    (*tho* for *the*) is not caught, and neither is a word one system happens to
    share. *Edits to correct* is the edit distance to the nearest word both
    systems produced on that page.
    """)
    return


@app.cell
def _(Levenshtein, PROJECT_ROOT, mo, pd):
    import re as _re

    from wordfreq import zipf_frequency

    _check = pd.read_parquet(PROJECT_ROOT / "data" / "production_240_frames" / "page_check.parquet")
    _word = _re.compile(r"[a-z]+")

    _rows = []
    for _r in _check.itertuples():
        _gt = _word.findall(_r.gt_text)
        _nls, _new = set(_word.findall(_r.nls_text)), set(_word.findall(_r.kept_text))
        _both = _nls & _new
        for _i, _w in enumerate(_gt):
            if len(_w) < 2 or _w in _nls or _w in _new or zipf_frequency(_w, "en") > 0:
                continue
            _cands = [c for c in _both if abs(len(c) - len(_w)) <= 2]
            _fix = min(_cands, key=lambda c: (Levenshtein.distance(_w, c), -zipf_frequency(c, "en")), default=None)
            _rows.append({
                "gt_page": _r.gt_page,
                "word": _w,
                "both_systems_read": _fix,
                "edits": Levenshtein.distance(_w, _fix) if _fix else len(_w),
                "context": " ".join(_gt[max(0, _i - 4) : _i + 5]),
            })
    gt_nonwords = pd.DataFrame(_rows)

    _gt_words = sum(len(_word.findall(t)) for t in _check.gt_text)
    _gt_chars = int(_check.gt_chars.sum())
    _edits = int(gt_nonwords.edits.sum())
    _pooled = lambda col: float((_check[col] * _check.gt_chars).sum() / _gt_chars)  # noqa: E731
    _nls_err, _new_err = _pooled("nls_spacer"), _pooled("spacer")

    _top = (
        gt_nonwords.groupby("word")
        .agg(count=("word", "size"), both_systems_read=("both_systems_read", "first"),
             pages=("gt_page", "nunique"), example=("context", "first"))
        .sort_values("count", ascending=False)
        .reset_index()
    )
    mo.vstack([
        mo.md(
            f"**{len(gt_nonwords):,} GT words** ({len(gt_nonwords) / _gt_words:.2%} of {_gt_words:,}), "
            f"{gt_nonwords.word.nunique():,} distinct, on {gt_nonwords.gt_page.nunique()} of {len(_check)} pages. "
            f"Correcting them takes about **{_edits:,} character edits, {_edits / _gt_chars:.2%} of the GT's "
            f"{_gt_chars:,} characters**. Measured against this GT, pooled SpACER is {_nls_err:.2%} for the NLS "
            f"text and {_new_err:.2%} for this dataset, so at least {_edits / _gt_chars / _nls_err:.0%} and "
            f"{_edits / _gt_chars / _new_err:.0%} of it is GT error of this kind alone."
        ),
        mo.ui.table(_top, selection=None, page_size=25),
    ])
    return (gt_nonwords,)


if __name__ == "__main__":
    app.run()
