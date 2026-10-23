# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "pyarrow",
#     "numpy",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    return PROJECT_ROOT, json, mo, np, pd, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Pixel budget: where DPI stops buying resolution

    Each OCR model has a largest input it was trained on. A crop whose long
    edge exceeds that limit is either shrunk back down by the server (so the
    extra DPI is thrown away) or accepted at a size the model never saw in
    training. Either way, raising DPI past the limit stops helping. This
    notebook measures, for the hand-transcribed crops at every DPI level, how
    many cross each model's limit; what DPI a whole page would get at those
    limits; and how the production segmentation's regions compare.

    It backs one or two sentences in the methods: why the pipeline OCRs region
    crops rather than whole pages, and why the DPI scan flattens.
    """)
    return


@app.cell
def _():
    # Long-edge input limits. olmOCR's is the size its own pipeline resizes
    # pages to; LightOn's is from the LightOnOCR-2 paper ("maximum longest-edge
    # resolution ... 1540 pixels"); DeepSeek's is its largest native mode
    # (Large, 1280x1280). DeepSeek and olmOCR differ by 8 px, so their curves
    # coincide; distinct markers keep both visible.
    CAPS = {
        "olmOCR-2": 1288,
        "LightOnOCR-2": 1540,
        "DeepSeek-OCR-2": 1280,
    }
    STYLE = {
        "olmOCR-2": ("#2a78d6", "o"),
        "LightOnOCR-2": ("#eb6834", "s"),
        "DeepSeek-OCR-2": ("#1baf7a", "D"),
    }
    PRESET_NAMES = {"olmocr": "olmOCR-2", "lightonocr": "LightOnOCR-2", "deepseek-ocr": "DeepSeek-OCR-2"}
    return CAPS, PRESET_NAMES, STYLE


@app.cell
def _(PROJECT_ROOT, np, pd):
    crops = pd.read_csv(PROJECT_ROOT / "data" / "data_crops_gt_dpi" / "manifest.csv")
    crops["long"] = crops[["resized_w", "resized_h"]].max(axis=1)
    crops["kind"] = np.select(
        [crops.ssu_id.str.contains("masthead"), crops.ssu_id.str.contains("col")],
        ["masthead", "column"],
        "other",
    )
    return (crops,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Benchmark crops over each limit, by DPI
    """)
    return


@app.cell
def _(CAPS, crops, pd):
    over_by_dpi = pd.DataFrame(
        [
            {
                "dpi": dpi,
                "median long edge (px)": int(g.long.median()),
                "p90 long edge (px)": int(g.long.quantile(0.9)),
                **{f"% over {m} ({c})": round(100 * (g.long > c).mean(), 1) for m, c in CAPS.items()},
            }
            for dpi, g in crops.groupby("dpi")
        ]
    )
    over_by_dpi
    return (over_by_dpi,)


@app.cell
def _(crops, mo):
    dpi_pick = mo.ui.dropdown(
        [str(d) for d in sorted(crops.dpi.unique())], value="300", label="DPI for the crop-type breakdown"
    )
    dpi_pick
    return (dpi_pick,)


@app.cell
def _(CAPS, crops, dpi_pick, pd):
    _g = crops[crops.dpi == int(dpi_pick.value)]
    # Mastheads are long and thin, so they cross the limit at a much lower DPI
    # than columns; "other" regions are short and never do.
    pd.DataFrame(
        {f"% over {m}": _g.groupby("kind").long.apply(lambda x, c=c: round(100 * (x > c).mean(), 1)) for m, c in CAPS.items()}
    ).assign(n=_g.groupby("kind").size())
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Whole pages

    The long edge of every production page in inches (scan pixels over the
    scan's recorded DPI), and the DPI a whole page gets if sent at each model's
    limit. This is the argument for cropping: at the limit, a full page lands
    on the steep part of the DPI curve.
    """)
    return


@app.cell
def _(CAPS, PROJECT_ROOT, np, pd):
    prod = pd.read_parquet(
        PROJECT_ROOT / "data" / "production" / "manifest.parquet",
        columns=["page_id", "raw_w", "raw_h", "raw_dpi", "label", "long_side", "keep"],
    )
    _pages = prod.drop_duplicates("page_id")
    page_inches = np.maximum(_pages.raw_w, _pages.raw_h) / _pages.raw_dpi
    whole_page = pd.DataFrame(
        [
            {
                "model": m,
                "limit (px)": c,
                "whole-page DPI, median": round(float(np.median(c / page_inches)), 0),
                "IQR": "{:.0f}-{:.0f}".format(*np.quantile(c / page_inches, [0.25, 0.75])),
            }
            for m, c in CAPS.items()
        ]
    )
    whole_page.attrs["pages"] = len(_pages)
    whole_page.attrs["inches"] = float(np.median(page_inches))
    whole_page
    return prod, whole_page


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Production regions

    The benchmark crops are whole column segments; the production
    segmentation cuts pages more finely (paragraphs, headlines, list items).
    Production crops are cut at 300 DPI, and `long_side` is measured in that
    frame. The question for splitting crops further is how many production
    regions still exceed a model's limit, and how long the longest ones are.
    """)
    return


@app.cell
def _(CAPS, np, pd, prod):
    _kept = prod[prod.keep]
    _rows = []
    for _label, _g in [("all", _kept)] + list(_kept.groupby("label")):
        _rows.append(
            {
                "label": _label,
                "regions": len(_g),
                "median long edge (px @300)": int(_g.long_side.median()),
                "p99 (px)": int(_g.long_side.quantile(0.99)),
                "longest (in)": round(_g.long_side.max() / 300, 1),
                **{f"% over {m}": round(100 * (_g.long_side > c).mean(), 2) for m, c in CAPS.items()},
            }
        )
    prod_over = pd.DataFrame(_rows)

    # The DPI at which a region would hit the limit: below it the region fits
    # whole; above it the region would need splitting to keep that DPI.
    _inches = _kept.long_side / 300
    fit_dpi = pd.DataFrame(
        {
            m: {
                "median region fits up to (DPI)": round(float(np.median(c / _inches)), 0),
                "p90-longest region fits up to (DPI)": round(float(np.quantile(c / _inches, 0.1)), 0),
            }
            for m, c in CAPS.items()
        }
    ).T
    prod_over
    return fit_dpi, prod_over


@app.cell
def _(fit_dpi):
    fit_dpi
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Figure

    (a) share of benchmark crops whose long edge exceeds each model's limit,
    by DPI. (b) the DPI a crop effectively keeps if the server shrinks it to the
    limit, for the longest tenth of column crops (10th percentile of effective
    DPI), against the DPI it was rendered at; the grey diagonal is no loss. The
    median column crop never reaches any limit, so it would sit on the diagonal.
    olmOCR's and DeepSeek's limits differ by 8 px, so their lines coincide. (c) long edge of production regions at 300 DPI,
    with each model's limit marked.
    """)
    return


@app.cell
def _(CAPS, PROJECT_ROOT, STYLE, crops, np, plt, prod):
    TEXT, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e2dc"
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
        }
    )
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    _dpis = np.array(sorted(crops.dpi.unique()))
    _cols = crops[crops.kind == "column"]

    for _m, _cap in CAPS.items():
        _col, _mk = STYLE[_m]
        _over = [100 * (crops.long[crops.dpi == d] > _cap).mean() for d in _dpis]
        ax_a.plot(_dpis, _over, "-" + _mk, color=_col, lw=2, ms=5, mec="white", mew=1.2)
        _eff = [
            np.quantile(d * np.minimum(1, _cap / _cols.long[_cols.dpi == d]), 0.1) for d in _dpis
        ]
        ax_b.plot(_dpis, _eff, "-" + _mk, color=_col, lw=2, ms=5, mec="white", mew=1.2)
        ax_c.axvline(_cap, color=_col, lw=1.5, ls="--")

    ax_a.set(xlabel="rendered DPI", ylabel="crops over the limit (%)")
    ax_a.set_title("(a) benchmark crops", loc="left", color=TEXT)
    ax_b.plot(_dpis, _dpis, color=MUTED, lw=1, zorder=0)
    ax_b.set(xlabel="rendered DPI", ylabel="effective DPI if shrunk to limit")
    ax_b.set_title("(b) longest 10% of columns", loc="left", color=TEXT)

    _kept = prod[prod.keep]
    ax_c.hist(_kept.long_side, bins=np.arange(0, 2600, 50), color=MUTED, edgecolor="white", linewidth=0.5)
    ax_c.set(xlabel="long edge at 300 DPI (px)", ylabel="production regions", xlim=(0, 2600))
    ax_c.set_title("(c) production regions", loc="left", color=TEXT)

    _h = [
        plt.Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], lw=2, ms=5, mec="white", mew=1.2)
        for m in CAPS
    ]
    fig.legend(_h, [f"{m} ({c} px)" for m, c in CAPS.items()], loc="outside lower center", ncol=3, frameon=False)

    _out = PROJECT_ROOT / "data" / "figures"
    _out.mkdir(parents=True, exist_ok=True)
    fig.savefig(_out / "pixel_budget.pdf", bbox_inches="tight")
    fig.savefig(_out / "pixel_budget.png", dpi=200, bbox_inches="tight")
    fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Does the server shrink over-limit crops?

    "Over the limit" means one of two things: the server shrinks the image (the
    extra DPI is discarded) or accepts it (the model sees a larger image than it
    was trained on). Each batch response reports `usage.prompt_tokens`, which is
    dominated by image tokens. If image tokens stop growing with pixel area once
    a crop passes the limit, the server is shrinking it; if they keep growing,
    it is not. Reads any `sc_*` run whose raw batch output has been downloaded.
    """)
    return


@app.cell
def _(PRESET_NAMES, PROJECT_ROOT, crops, json, pd):
    _rows = []
    for _raw in sorted((PROJECT_ROOT / "output" / "ocr_batches").glob("sc_*/raw/*_output.jsonl")):
        _preset = next((p for p in PRESET_NAMES if f"_{p}_" in _raw.parent.parent.name), None)
        if _preset is None:
            continue
        with _raw.open() as _fh:
            for _line in _fh:
                _rec = json.loads(_line)
                _usage = ((_rec.get("response") or {}).get("body") or {}).get("usage") or {}
                if "prompt_tokens" in _usage:
                    _rows.append(
                        {
                            "model": PRESET_NAMES[_preset],
                            "crop_id": _rec["custom_id"].split("__s")[0],
                            "prompt_tokens": _usage["prompt_tokens"],
                        }
                    )
    usage = pd.DataFrame(_rows, columns=["model", "crop_id", "prompt_tokens"]).drop_duplicates(["model", "crop_id"])
    usage = usage.merge(
        crops.rename(columns={"custom_id": "crop_id"})[["crop_id", "resized_w", "resized_h", "long"]], on="crop_id"
    )
    usage["pixels"] = usage.resized_w * usage.resized_h
    return (usage,)


@app.cell
def _(CAPS, STYLE, mo, plt, usage):
    if usage.empty:
        _out = mo.md(
            "_No downloaded `sc_*` runs with usage data yet. This fills in once the pilot is back._"
        )
    else:
        _models = [m for m in CAPS if (usage.model == m).any()]
        _fig, _axes = plt.subplots(1, len(_models), figsize=(2.4 * len(_models), 2.3), constrained_layout=True, squeeze=False)
        for _ax, _m in zip(_axes[0], _models):
            _u = usage[usage.model == _m]
            _over = _u.long > CAPS[_m]
            _col, _mk = STYLE[_m]
            _ax.scatter(_u.pixels[~_over] / 1e6, _u.prompt_tokens[~_over], s=12, color=_col, marker=_mk, label="within limit")
            _ax.scatter(_u.pixels[_over] / 1e6, _u.prompt_tokens[_over], s=12, facecolors="white", edgecolors=_col, marker=_mk, label="over limit")
            _ax.set(xlabel="crop pixels (millions)", ylabel="prompt tokens")
            _ax.set_title(_m, loc="left", fontsize=8)
        _axes[0][0].legend(frameon=False, fontsize=7)
        _out = _fig
    _out
    return


@app.cell
def _(CAPS, mo, over_by_dpi, prod_over, whole_page):
    _r160 = over_by_dpi.set_index("dpi").loc[160]
    _over160 = [_r160[f"% over {m} ({c})"] for m, c in CAPS.items()]
    _all = prod_over.set_index("label").loc["all"]
    _prod = [_all[f"% over {m}"] for m in CAPS]
    mo.md(
        f"""
    ## Methods sentences (draft)

    > The OCR models accept inputs up to a long edge of {min(c for c in whole_page["limit (px)"])}–{max(c for c in whole_page["limit (px)"])} px.
    > A full page of *The Spiritualist* (median long edge {whole_page.attrs['inches']:.1f} in, {whole_page.attrs['pages']:,} pages)
    > sent at that limit is rendered at only {whole_page['whole-page DPI, median'].min():.0f}–{whole_page['whole-page DPI, median'].max():.0f} DPI,
    > on the steep part of the DPI curve, so we OCR region crops instead. Crops exceed the limit from 140 DPI
    > ({min(_over160):.0f}–{max(_over160):.0f}% of benchmark crops at 160 DPI), which bounds the useful resolution from above and
    > explains why accuracy flattens with DPI. Production regions are smaller: {min(_prod):.2f}–{max(_prod):.2f}% exceed
    > the limit at 300 DPI.
    """
    )
    return


if __name__ == "__main__":
    app.run()
