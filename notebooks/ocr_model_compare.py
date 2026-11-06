# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "numpy",
#     "mote_error",
# ]
#
# [tool.uv.sources]
# mote_error = { path = "/home/jbantu/mote_error", editable = true }
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import difflib
    import html
    import itertools
    import re
    import sys
    from functools import lru_cache
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    from mote_error.ocr import spacer, text_to_counter

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
    from build_results import load_results
    from normalise import normalise

    return (
        PROJECT_ROOT,
        Path,
        difflib,
        html,
        itertools,
        load_results,
        lru_cache,
        mo,
        normalise,
        np,
        pd,
        re,
        spacer,
        text_to_counter,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Compare the three OCR models, crop by crop

    Pick a **run set**, **DPI**, **temperature** and **sample**; the table lists
    every ground-truth paragraph crop with each model's SpACER and how much the
    three models disagree with each other. Sort or filter it, then either click a
    row (single selection) or use the **page** / **region** dropdowns below it to
    see the crop, the ground truth and the three outputs side by side.

    - *SpACER* is scored against the ground truth with `scripts/pipeline/normalise.py`
      on both sides, exactly as in the other notebooks.
    - *disagreement* is the mean SpACER between the three outputs, in both
      directions, with no ground truth involved. High disagreement with low
      error means a model got something others missed; high on both is usually a
      hard crop or a loop.
    - In the text panels, words that differ from the ground truth after normalisation (case, curly vs
      straight quotes and markdown are ignored, as in scoring) are
      <mark style="background:#f8b4b4">highlighted</mark>. Words the output dropped
      entirely are not marked; compare against the ground-truth panel.
    """)
    return


@app.cell
def _(PROJECT_ROOT, Path, re):
    OCR_ROOT: Path = PROJECT_ROOT / "output" / "ocr_batches"
    PRESETS = {"olmocr": "olmOCR-2", "lightonocr": "LightOnOCR-2", "deepseek-ocr": "DeepSeek-OCR-2"}
    # Runs with a suffix after the temperature (non-recommended settings) are skipped.
    _pat = re.compile(r"^sc_(?P<pilot>pilot_)?(?P<model>[a-z-]+)_(?P<dpi>\d+)_t(?P<temp>[\d.]+)$")
    RUNS = []
    for _d in sorted(OCR_ROOT.glob("sc_*")):
        _m = _pat.match(_d.name)
        if _m and _m["model"] in PRESETS and list((_d / "raw").glob("*_output.jsonl")):
            RUNS.append(
                {
                    "set": "pilot" if _m["pilot"] else "grid",
                    "model": PRESETS[_m["model"]],
                    "dpi": int(_m["dpi"]),
                    "temp": float(_m["temp"]),
                    "dir": _d.name,
                }
            )
    return OCR_ROOT, PRESETS, RUNS


@app.cell
def _(OCR_ROOT: "Path", load_results, lru_cache, np, pd):
    @lru_cache(maxsize=16)
    def read_run(run_dir: str) -> pd.DataFrame:
        """crop_id, sample, ocr_text, finish_reason for one run (cached)."""
        res = (
            pd.DataFrame.from_dict(load_results(OCR_ROOT / run_dir / "raw"), orient="index")
            .rename_axis("custom_id")
            .reset_index()
        )
        if "finish_reason" not in res:
            res["finish_reason"] = np.nan
        res["crop_id"] = res.custom_id.str.split("__s").str[0]
        res["sample"] = res.custom_id.str.extract(r"__s(\d+)$")[0].fillna("0").astype(int)
        res["ocr_text"] = res.ocr_text.fillna("").astype(str)
        return res[["crop_id", "sample", "ocr_text", "finish_reason"]]

    return (read_run,)


@app.cell
def _(PROJECT_ROOT, normalise, pd, text_to_counter):
    GT = pd.read_csv(PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv")
    GT = GT.rename(columns={"custom_id": "crop_id"})
    GT["gt_text"] = GT.gt_text.fillna("").astype(str)
    GT["gn"] = GT.gt_text.map(normalise)
    GT["gt_counter"] = GT.gn.map(text_to_counter)
    GT["region"] = GT.ssu_id + "_p" + GT.para.astype(str).str.zfill(2)
    GT = GT.set_index("crop_id", drop=False)
    return (GT,)


@app.cell
def _(mo):
    run_set = mo.ui.radio(["pilot", "grid"], value="grid", label="run set", inline=True)
    run_set
    return (run_set,)


@app.cell
def _(PRESETS, RUNS, mo, pd, run_set):
    _runs = pd.DataFrame(RUNS)
    _runs = _runs[_runs.set == run_set.value]
    # Only offer (dpi, temp) combinations that every model has, so all three columns fill.
    _have = _runs.groupby(["dpi", "temp"]).model.nunique()
    _full = _have[_have == len(PRESETS)].reset_index()
    _dpis = sorted(_full.dpi.unique())
    _temps = sorted(_full.temp.unique())
    dpi_sel = mo.ui.dropdown([str(d) for d in _dpis], value=str(_dpis[0]) if _dpis else None, label="DPI")
    temp_sel = mo.ui.dropdown(
        [f"{t:g}" for t in _temps], value=f"{_temps[0]:g}" if _temps else None, label="temperature"
    )
    FULL = set(zip(_full.dpi, _full.temp))
    mo.hstack([dpi_sel, temp_sel], justify="start")
    return FULL, dpi_sel, temp_sel


@app.cell
def _(FULL, GT, PRESETS, RUNS, dpi_sel, mo, pd, read_run, run_set, temp_sel):
    mo.stop(dpi_sel.value is None or temp_sel.value is None, mo.md("No runs found for this run set."))
    DPI, TEMP = int(dpi_sel.value), float(temp_sel.value)
    mo.stop(
        (DPI, TEMP) not in FULL,
        mo.callout(f"Not every model has a run at DPI {DPI}, T={TEMP:g}; pick another combination.", kind="warn"),
    )
    _dirs = {
        r["model"]: r["dir"]
        for r in RUNS
        if r["set"] == run_set.value and r["dpi"] == DPI and r["temp"] == TEMP
    }
    MODEL_NAMES = [PRESETS[p] for p in PRESETS]
    LONG = pd.concat(
        [read_run(_dirs[_m]).assign(model=_m) for _m in MODEL_NAMES], ignore_index=True
    )
    LONG = LONG[LONG.crop_id.isin(GT.index)]
    _max_sample = int(LONG["sample"].max())
    sample_sel = mo.ui.slider(
        0, _max_sample, value=0, step=1, label=f"sample (0–{_max_sample})", show_value=True
    )
    sample_sel
    return DPI, LONG, MODEL_NAMES, TEMP, sample_sel


@app.cell
def _(
    GT,
    LONG,
    MODEL_NAMES,
    itertools,
    normalise,
    pd,
    sample_sel,
    spacer,
    text_to_counter,
):
    _s = LONG[LONG["sample"] == sample_sel.value]
    TEXT = {m: dict(zip(g.crop_id, g.ocr_text)) for m, g in _s.groupby("model")}
    FINISH = {m: dict(zip(g.crop_id, g.finish_reason)) for m, g in _s.groupby("model")}
    _crops = sorted(set().union(*[set(TEXT.get(m, {})) for m in MODEL_NAMES]))
    _rows = []
    for _c in _crops:
        _gt = GT.loc[_c]
        _row = {"page": _gt.page_id, "region": _gt.region, "gt_chars": len(_gt.gn)}
        _cnt = {}
        for _m in MODEL_NAMES:
            _t = TEXT.get(_m, {}).get(_c)
            if _t is None:
                _row[_m] = float("nan")
                continue
            _cnt[_m] = text_to_counter(normalise(_t))
            _row[_m] = round(spacer(_gt.gt_counter, _cnt[_m]), 4)
        # Mean pairwise SpACER, both directions (it normalises by its reference).
        _pairs = [
            spacer(_cnt[a], _cnt[b]) + spacer(_cnt[b], _cnt[a])
            for a, b in itertools.combinations(_cnt, 2)
        ]
        _row["disagreement"] = round(sum(_pairs) / (2 * len(_pairs)), 4) if _pairs else float("nan")
        _row["max_error"] = round(max(_row[_m] for _m in _cnt), 4) if _cnt else float("nan")
        _row["crop_id"] = _c
        _rows.append(_row)
    TABLE = pd.DataFrame(_rows)
    return FINISH, TABLE, TEXT


@app.cell
def _(TABLE, mo):
    mo.md(f"""
    ### Crops ({len(TABLE)})\n\nSort by clicking a column header; use the filter "
        "icon on a column for ranges. Select one row to view it below.
    """)
    return


@app.cell
def _(TABLE, mo):
    table = mo.ui.table(
        TABLE.drop(columns="crop_id"),
        selection="single",
        page_size=15,
        show_column_summaries=True,
        label="",
    )
    table
    return (table,)


@app.cell
def _(TABLE, mo, table):
    _pages = sorted(TABLE.page.unique())
    page_sel = mo.ui.dropdown(_pages, value=_pages[0], label="page")
    _sel = table.value
    mo.md(
        "Table row selected: "
        + (f"**{_sel.iloc[0].page} / {_sel.iloc[0].region}** (the dropdowns are ignored)" if len(_sel) else "none")
        + "; otherwise choose below."
    )
    return (page_sel,)


@app.cell
def _(TABLE, mo, page_sel):
    _regions = sorted(TABLE[TABLE.page == page_sel.value].region)
    region_sel = mo.ui.dropdown(_regions, value=_regions[0], label="region")
    mo.hstack([page_sel, region_sel], justify="start")
    return (region_sel,)


@app.cell
def _(GT, PROJECT_ROOT, TABLE, page_sel, region_sel, table):
    _t = table.value
    if len(_t):
        _page, _region = _t.iloc[0].page, _t.iloc[0].region
    else:
        _page, _region = page_sel.value, region_sel.value
    CROP_ID = TABLE[(TABLE.page == _page) & (TABLE.region == _region)].crop_id.iloc[0]
    CROP = GT.loc[CROP_ID]
    CROP_FILE = PROJECT_ROOT / CROP.crop_path
    return CROP, CROP_FILE, CROP_ID


@app.cell
def _(difflib, html, normalise):
    def diff_html(gt: str, out: str) -> str:
        """Output text with the words that differ from the GT highlighted.

        Word-level: words are split on whitespace and shown as printed, but
        compared after `normalise`, as scoring does.
        """
        a, b = gt.split(), out.split()
        # Match on the scorer's normalisation (curly/straight quotes, case, markdown)
        # so only differences that cost SpACER are highlighted; show the raw words.
        # A word that normalises to nothing (a bare "**") matches nothing and shows.
        a_key = [normalise(w) for w in a]
        b_key = [normalise(w) for w in b]
        sm = difflib.SequenceMatcher(None, a_key, b_key, autojunk=False)
        parts = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                parts.append(html.escape(" ".join(b[j1:j2])))
                continue
            if j2 > j1:
                parts.append(f'<mark style="background:#f8b4b4;color:#111">{html.escape(" ".join(b[j1:j2]))}</mark>')
        return " ".join(parts)

    def panel(title: str, body_html: str, note: str = "") -> str:
        return (
            '<div style="flex:1;min-width:260px;border:1px solid #8885;border-radius:6px;padding:8px 10px">'
            f'<div style="font-weight:600;margin-bottom:4px">{title}</div>'
            f'<div style="font-size:12px;opacity:.7;margin-bottom:6px">{note}</div>'
            f'<div style="white-space:pre-wrap;line-height:1.45;font-family:ui-serif,Georgia,serif;font-size:14px">{body_html}</div>'
            "</div>"
        )

    return diff_html, panel


@app.cell
def _(
    CROP,
    CROP_FILE,
    CROP_ID,
    DPI,
    FINISH,
    MODEL_NAMES,
    TABLE,
    TEMP,
    TEXT,
    diff_html,
    html,
    mo,
    panel,
    sample_sel,
):
    _row = TABLE[TABLE.crop_id == CROP_ID].iloc[0]
    _head = mo.md(
        f"## {CROP.page_id} / {CROP.region}\n\nDPI {DPI} · T={TEMP:g} · sample {sample_sel.value} · "
        f"{CROP.n_rows} GT lines · {len(CROP.gn)} reference characters · "
        f"disagreement **{_row.disagreement:.3f}**"
    )
    _img = mo.image(CROP_FILE.read_bytes(), alt=CROP_ID, style={"max-width": "100%"}) if CROP_FILE.exists() else mo.md(
        f"*crop image not found: `{CROP_FILE}`*"
    )
    _panels = [panel("Ground truth", html.escape(CROP.gt_text), "reference text")]
    for _m in MODEL_NAMES:
        _t = TEXT.get(_m, {}).get(CROP_ID)
        if _t is None:
            _panels.append(panel(_m, "<i>no output for this sample</i>"))
            continue
        _fin = FINISH.get(_m, {}).get(CROP_ID)
        _note = f"SpACER {_row[_m]:.3f}" + (f" · finish: {_fin}" if isinstance(_fin, str) else "")
        _panels.append(panel(_m, diff_html(CROP.gt_text, _t), _note))
    mo.vstack(
        [
            _head,
            _img,
            mo.Html('<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:stretch">' + "".join(_panels) + "</div>"),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
