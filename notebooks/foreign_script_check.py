# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "pyarrow",
#     "plotnine",
#     "tqdm",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import difflib
    import hashlib
    import html
    import json
    import re
    import sys
    from functools import lru_cache
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import plotnine as p9

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
    from build_results import load_results
    from normalise import normalise

    OCR_ROOT = PROJECT_ROOT / "output" / "ocr_batches"
    CACHE = PROJECT_ROOT / "data" / "analysis" / "script_check"
    CACHE.mkdir(parents=True, exist_ok=True)
    MANIFEST = PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv"
    FIG_DIR = PROJECT_ROOT / "data" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return (
        CACHE,
        FIG_DIR,
        MANIFEST,
        OCR_ROOT,
        PROJECT_ROOT,
        difflib,
        hashlib,
        html,
        json,
        load_results,
        lru_cache,
        mo,
        normalise,
        p9,
        pd,
        re,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Foreign-script check on the sampling grid

    The earlier column-crop runs showed Cyrillic and CJK characters creeping into
    the output as temperature rose. This repeats the check on the new grid
    (GT paragraph crops; olmOCR-2, LightOnOCR-2, DeepSeek-OCR-2; every DPI and
    temperature). None of these scripts has any legitimate place in this
    English Victorian corpus; the GT row below confirms it.

    Counts come from the raw model output (before normalisation). Each stage is
    parsed once and cached in `data/analysis/script_check/`; a stage is only
    read once all its batches have finished.
    """)
    return


@app.cell
def _(re):
    SCRIPTS = {
        "Cyrillic": r"Ѐ-ԯ",
        "CJK ideographs": r"㐀-䶿一-鿿豈-﫿",
        "Kana": r"぀-ヿㇰ-ㇿ",
        "Hangul": r"ᄀ-ᇿ㄰-㆏가-힯",
    }
    PATTERNS = {k: re.compile(f"[{v}]") for k, v in SCRIPTS.items()}
    FOREIGN = re.compile(f"[{''.join(SCRIPTS.values())}]+")

    def count_scripts(text: str) -> dict:
        return {k: len(p.findall(text)) for k, p in PATTERNS.items()}

    return FOREIGN, SCRIPTS, count_scripts


@app.cell
def _(CACHE, OCR_ROOT, count_scripts, hashlib, json, load_results, pd, re):
    PRESET_NAMES = {"olmocr": "olmOCR-2", "lightonocr": "LightOnOCR-2", "deepseek-ocr": "DeepSeek-OCR-2"}
    STAGE = re.compile(r"^sc_(?!pilot_)(?P<preset>[a-z-]+)_(?P<dpi>\d+)_t(?P<temp>[\d.]+)$")
    FINISHED = {"downloaded", "failed", "expired", "cancelled"}

    def stage_counts(d) -> pd.DataFrame | None:
        bj = d / "batches.json"
        files = sorted((d / "raw").glob("*_output.jsonl"))
        if not files or not bj.exists() or not all(c["status"] in FINISHED for c in json.loads(bj.read_text())):
            return None
        fp = hashlib.sha256(json.dumps([(f.name, f.stat().st_size) for f in files]).encode()).hexdigest()[:12]
        cached = CACHE / f"{d.name}__{fp}.parquet"
        if cached.exists():
            return pd.read_parquet(cached)
        for old in CACHE.glob(f"{d.name}__*.parquet"):
            old.unlink()
        res = load_results(d / "raw")
        rows = [
            {"custom_id": cid, "out_chars": len(r["ocr_text"]), **count_scripts(r["ocr_text"])}
            for cid, r in res.items()
            if r["error"] is None and r["ocr_text"] is not None
        ]
        df = pd.DataFrame(rows)
        df.to_parquet(cached)
        return df

    _parts = []
    for _d in sorted(OCR_ROOT.glob("sc_*")):
        _m = STAGE.match(_d.name)
        if not _m:
            continue
        _df = stage_counts(_d)
        if _df is None:
            continue
        _parts.append(_df.assign(
            model=PRESET_NAMES.get(_m["preset"], _m["preset"]),
            dpi=int(_m["dpi"]),
            temp=float(_m["temp"]),
            stage=_d.name,
        ))
    outputs = pd.concat(_parts, ignore_index=True)
    return (outputs,)


@app.cell
def _():
    MAX_TEMP = 1.0  # the full sweep; the T = 2 probe (300 DPI only) is kept apart
    MODEL_ORDER = ["olmOCR-2", "LightOnOCR-2", "DeepSeek-OCR-2"]
    return MAX_TEMP, MODEL_ORDER


@app.cell
def _(MAX_TEMP, MODEL_ORDER, SCRIPTS, outputs, pd):
    outputs["model"] = pd.Categorical(outputs.model, MODEL_ORDER)
    outputs["temperature"] = outputs.temp.map(lambda t: "greedy" if t == 0 else f"T={t:g}")
    outputs["temperature"] = pd.Categorical(
        outputs.temperature, outputs.sort_values("temp").temperature.unique()
    )
    outputs["Any"] = outputs[list(SCRIPTS)].sum(axis=1)
    sweep = outputs[outputs.temp <= MAX_TEMP]
    probe = outputs[outputs.temp > MAX_TEMP]

    def foreign_share(df, by):
        """Per group and script: % of outputs containing it, and its characters per 10k output characters."""
        _long = df.melt(
            id_vars=[*by, "out_chars"], value_vars=["Any", *SCRIPTS], var_name="script", value_name="n"
        )
        _long["script"] = pd.Categorical(_long.script, ["Any", *SCRIPTS])
        out = (
            _long.assign(has=_long.n > 0)
            .groupby([*by, "script"], observed=True)
            .agg(outputs=("n", "size"), pct_outputs=("has", "mean"), chars=("n", "sum"), out_chars=("out_chars", "sum"))
            .reset_index()
        )
        out["pct_outputs"] *= 100
        out["per_10k_chars"] = 1e4 * out.chars / out.out_chars
        return out.drop(columns=["chars", "out_chars"])

    return foreign_share, probe, sweep


@app.cell
def _(MANIFEST, SCRIPTS, count_scripts, mo, outputs, pd):
    _gt = pd.read_csv(MANIFEST).drop_duplicates("custom_id")
    _gt_counts = pd.DataFrame([count_scripts(str(t)) for t in _gt.gt_text])
    mo.md(
        f"**Outputs read:** {len(outputs):,} across "
        f"{outputs.groupby(['model', 'dpi', 'temp'], observed=True).ngroups} stages.  \n"
        f"**GT baseline:** {len(_gt):,} crops; foreign characters per script: "
        + ", ".join(f"{k} {int(_gt_counts[k].sum())}" for k in SCRIPTS)
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Temperature

    Share of outputs containing each script, pooled over DPI, greedy to T = 1.
    A single stray character counts the output.
    """)
    return


@app.cell
def _(foreign_share, sweep):
    by_temp = foreign_share(sweep, ["model", "temp"])
    by_temp
    return (by_temp,)


@app.cell
def _(by_temp, p9):
    (
        p9.ggplot(by_temp, p9.aes("temp", "pct_outputs", colour="model"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~script", nrow=1)
        + p9.labs(x="temperature (0 = greedy)", y="% of outputs containing script", colour="")
        + p9.theme_bw()
        + p9.theme(figure_size=(12, 3.6), legend_position="bottom")
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. DPI

    Share of outputs with any foreign script, by DPI and temperature.
    """)
    return


@app.cell
def _(foreign_share, sweep):
    by_dpi = foreign_share(sweep, ["model", "dpi", "temperature"])
    by_dpi = by_dpi[by_dpi.script == "Any"]
    by_dpi["temperature"] = by_dpi.temperature.cat.remove_unused_categories()
    by_dpi
    return (by_dpi,)


@app.cell
def _(FIG_DIR, by_dpi, p9):
    _plot = (
        p9.ggplot(by_dpi, p9.aes("dpi", "pct_outputs", colour="temperature"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~model")
        + p9.labs(
            title="Foreign-script characters in OCR output by DPI and temperature",
            x="DPI", y="% of outputs with foreign script", colour="",
        )
        + p9.theme_bw()
        #+ p9.scale_y_log10()
        + p9.theme(figure_size=(10, 3.6))
    )
    _plot.save(FIG_DIR / "foreign_script_dpi.png", dpi=300, verbose=False)
    _plot.draw()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Mean and median rate over pages

    Each page's outputs (one model, DPI and temperature, all samples) are pooled
    into two rates: the % of its outputs containing any foreign script, and
    foreign characters per 10k output characters. Mean and median are over
    pages, pooled over DPI, as in `grid_plots.py`. The median shows whether the
    contamination is spread across pages or concentrated on a few.
    """)
    return


@app.cell
def _(GT, sweep):
    by_page = (
        sweep.assign(
            page_id=GT.page_id.reindex(sweep.custom_id.str.replace(r"__s\d+$", "", regex=True)).values,
            has=sweep.Any > 0,
        )
        .groupby(["model", "temp", "dpi", "page_id"], observed=True)
        .agg(pct_outputs=("has", "mean"), foreign=("Any", "sum"), out_chars=("out_chars", "sum"))
        .reset_index()
    )
    by_page["pct_outputs"] *= 100
    by_page["per_10k_chars"] = 1e4 * by_page.foreign / by_page.out_chars

    page_rates = by_page.groupby(["model", "temp"], observed=True)[["pct_outputs", "per_10k_chars"]].agg(["mean", "median"])
    page_rates.columns = [f"{metric}_{stat}" for metric, stat in page_rates.columns]
    page_rates = page_rates.reset_index()
    page_rates
    return by_page, page_rates


@app.cell
def _(by_page, mo):
    model_rates = by_page.groupby("model", observed=True).per_10k_chars.agg(["mean", "median"]).round(2)
    mo.vstack([
        mo.md("**Foreign characters per 10k output characters, per page**: the whole sweep (greedy to T = 1, every DPI)"),
        model_rates,
    ])
    return


@app.cell
def _(p9, page_rates):
    _d = page_rates.melt(id_vars=["model", "temp"], var_name="measure", value_name="rate")
    _d[["metric", "statistic"]] = _d.measure.str.rsplit("_", n=1, expand=True)
    _d["metric"] = _d.metric.map({"pct_outputs": "% of outputs", "per_10k_chars": "per 10k characters"})
    (
        p9.ggplot(_d, p9.aes("temp", "rate", colour="statistic"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_grid("metric ~ model", scales="free_y")
        + p9.labs(x="temperature (0 = greedy)", y="foreign-script rate per page", colour="")
        + p9.theme_bw()
        + p9.theme(figure_size=(10, 6))
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. The T = 2 probe

    T = 2 was only run at 300 DPI, so it is compared with the sweep at 300 DPI
    rather than pooled with it.
    """)
    return


@app.cell
def _(foreign_share, outputs, probe):
    probe_300 = foreign_share(outputs[outputs.dpi.isin(probe.dpi.unique())], ["model", "temperature"])
    probe_300 = probe_300.pivot_table(
        index=["model", "temperature"], columns="script", values="pct_outputs", observed=True
    ).round(2)
    probe_300
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Examples

    The outputs with the most foreign characters for the chosen model and
    temperature. Select a row to compare it with the ground truth below: words
    that differ from the GT after normalisation are
    <mark style="background:#f8b4b4">highlighted</mark>, and foreign-script
    characters are <mark style="background:#7fb3f5">marked in blue</mark>.
    """)
    return


@app.cell
def _(MODEL_ORDER, mo, outputs):
    model_pick = mo.ui.dropdown(MODEL_ORDER, value=MODEL_ORDER[0], label="model")
    temp_pick = mo.ui.dropdown([f"{t:g}" for t in sorted(outputs.temp.unique())], value="1", label="temperature")
    mo.hstack([model_pick, temp_pick], justify="start")
    return model_pick, temp_pick


@app.cell
def _(SCRIPTS, mo, model_pick, outputs, temp_pick):
    _sel = outputs[(outputs.model == model_pick.value) & (outputs.temp == float(temp_pick.value))]
    examples = mo.ui.table(
        _sel[_sel.Any > 0]
        .sort_values("Any", ascending=False)[["custom_id", "dpi", "Any", *SCRIPTS, "out_chars", "stage"]]
        .head(200),
        selection="single",
        page_size=10,
    )
    examples
    return (examples,)


@app.cell
def _(MANIFEST, OCR_ROOT, load_results, lru_cache, pd):
    GT = pd.read_csv(MANIFEST).drop_duplicates("custom_id").set_index("custom_id")
    GT["gt_text"] = GT.gt_text.fillna("").astype(str)

    @lru_cache(maxsize=8)
    def read_stage(stage: str) -> dict:
        """custom_id -> load_results record for one stage (cached)."""
        return load_results(OCR_ROOT / stage / "raw")

    return GT, read_stage


@app.cell
def _(FOREIGN, difflib, html, normalise):
    def mark_foreign(text: str) -> str:
        return FOREIGN.sub(lambda m: f'<mark style="background:#7fb3f5;color:#111">{m[0]}</mark>', html.escape(text))

    def diff_html(gt: str, out: str) -> str:
        """Output text with the words that differ from the GT highlighted, compared
        after `normalise` as scoring does, and foreign-script characters marked."""
        a, b = gt.split(), out.split()
        sm = difflib.SequenceMatcher(None, [normalise(w) for w in a], [normalise(w) for w in b], autojunk=False)
        parts = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if j2 == j1:
                continue
            words = mark_foreign(" ".join(b[j1:j2]))
            parts.append(words if op == "equal" else f'<mark style="background:#f8b4b4;color:#111">{words}</mark>')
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
def _(GT, PROJECT_ROOT, diff_html, examples, html, mo, panel, read_stage):
    mo.stop(not len(examples.value), mo.md("*Select a row above to compare it with the ground truth.*"))
    _row = examples.value.iloc[0]
    _rec = read_stage(_row.stage)[_row.custom_id]
    _crop_id = _row.custom_id.split("__s")[0]
    _gt = GT.loc[_crop_id]
    _file = PROJECT_ROOT / _gt.crop_path
    _img = (
        mo.image(_file.read_bytes(), alt=_crop_id, style={"max-width": "100%"})
        if _file.exists() else mo.md(f"*crop image not found: `{_file}`*")
    )
    _panels = [
        panel("Ground truth", html.escape(_gt.gt_text), f"{len(_gt.gt_text)} characters"),
        panel(
            _row.stage, diff_html(_gt.gt_text, _rec["ocr_text"]),
            f"{_row.Any} foreign characters · {_row.out_chars} characters · finish: {_rec['finish_reason']}",
        ),
    ]
    mo.vstack([
        mo.md(f"### {_row.custom_id}"),
        _img,
        mo.Html('<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:stretch">' + "".join(_panels) + "</div>"),
    ])
    return


if __name__ == "__main__":
    app.run()
