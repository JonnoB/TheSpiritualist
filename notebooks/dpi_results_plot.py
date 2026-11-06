# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "matplotlib",
#     "seaborn",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    from PIL import Image

    sns.set_theme(style="whitegrid", context="notebook")
    # ColorBrewer Dark2 (qualitative), reused everywhere a fixed identity needs
    # colour: {mean, median} and the three SSU types.
    STAT_PAL = dict(zip(["mean", "median"], sns.color_palette("Dark2", n_colors=2)))
    SSU_PAL = dict(zip(["col", "masthead", "other"], sns.color_palette("Dark2", n_colors=3)))
    return Image, Path, SSU_PAL, STAT_PAL, mo, pd, plt, sns


@app.cell
def _(mo):
    mo.md("""
    # OCR quality DPI sweep

    Per-row CER/SpACER scores from `score_cer.py`, plotted against DPI.



    The **overall** CER/SpACER is heavily right-skewed. Most crops have very high quality OCR
    (median SpACER ~0.006 above 200 DPI), however a few examples have very high error due to hallucinations or the repitition loop, substantially increasing the mean error without impacting the median.
    """)
    return


@app.cell
def _(Path, pd):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    SCORED_CSV = PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops" / "dpi_olmocr" / "cer_by_dpi.csv"
    FIG_DIR = PROJECT_ROOT / "data" / "figures"

    scored = pd.read_csv(SCORED_CSV)
    dpi_levels = sorted(scored["dpi"].unique())
    return FIG_DIR, PROJECT_ROOT, dpi_levels, scored


@app.cell
def _(FIG_DIR, STAT_PAL, dpi_levels, plt, scored, sns):
    overall = (
        scored.groupby("dpi")[["cer", "spacer"]]
        .agg(["mean", "median"])
        .reindex(dpi_levels)
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)

    for _metric, _ax, _label in [("cer", axes[0], "CER"), ("spacer", axes[1], "SpACER")]:
        for _stat in ["mean", "median"]:
            sns.lineplot(x=dpi_levels, y=overall[(_metric, _stat)], marker="o",
                         color=STAT_PAL[_stat], label=_stat, ax=_ax)
        _ax.set_title(f"{_label} vs DPI")
        _ax.set_xlabel("DPI")
        _ax.set_ylabel(_label)
        _ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "DPI_sweep.pdf", bbox_inches="tight")
    #fig.savefig(FIG_DIR / "DPI_sweep.png", dpi=200, bbox_inches="tight")

    fig

    return (overall,)


@app.cell
def _(overall):
    overall
    return


@app.cell
def _(mo):
    mo.md("""
    ## Error concentration vs DPI

    For each DPI, what share of the *total* error is held by the worst 20% of
    crops (ranked by error at that DPI)? A flat, high line means error stays
    concentrated in a small tail across the whole sweep, not just at low DPI.
    """)
    return


@app.cell
def _(dpi_levels, plt, scored, sns):
    _pal = dict(zip(["cer", "spacer"], sns.color_palette("Dark2", n_colors=2)))

    def top20_share(metric, frac=0.2):
        shares = []
        for _dpi in dpi_levels:
            vals = scored.loc[scored["dpi"] == _dpi, metric].sort_values(ascending=False).values
            k = max(1, round(len(vals) * frac))
            shares.append(100 * vals[:k].sum() / vals.sum())
        return shares

    fig_conc, ax_conc = plt.subplots(figsize=(7, 4.5))
    for _metric, _label in [("cer", "CER"), ("spacer", "SpACER")]:
        sns.lineplot(x=dpi_levels, y=top20_share(_metric), marker="o",
                     color=_pal[_metric], label=_label, ax=ax_conc)
    ax_conc.set_xlabel("DPI")
    ax_conc.set_ylabel("% of total error held by worst 20% of crops")
    ax_conc.set_title("Error concentration vs DPI (top 20% largest errors)")
    ax_conc.set_ylim(0, 100)
    ax_conc.legend()
    fig_conc.tight_layout()
    fig_conc
    return


@app.cell
def _(mo):
    mo.md("""
    ## Breakdown by SSU type
    """)
    return


@app.cell
def _(FIG_DIR, SSU_PAL, dpi_levels, plt, scored, sns):
    def breakdown_fig(metric):
        mean_pv = scored.groupby(["dpi", "ssu_type"])[metric].mean().unstack().reindex(dpi_levels)
        median_pv = scored.groupby(["dpi", "ssu_type"])[metric].median().unstack().reindex(dpi_levels)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
        for col in mean_pv.columns:
            sns.lineplot(x=dpi_levels, y=mean_pv[col], marker="o", color=SSU_PAL[col], label=col, ax=axes[0])
            sns.lineplot(x=dpi_levels, y=median_pv[col], marker="o", color=SSU_PAL[col], label=col, ax=axes[1])

        axes[0].set_title(f"{metric} mean by SSU type")
        axes[1].set_title(f"{metric} median by SSU type")
        for ax in axes:
            ax.set_xlabel("DPI")
            ax.legend()
        axes[0].set_ylabel(metric)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"dpi_breakdown_{metric}.pdf", bbox_inches="tight")
        #fig.savefig(FIG_DIR / f"dpi_breakdown_{metric}.png", dpi=200, bbox_inches="tight")
        return fig

    breakdown_fig("cer")
    return (breakdown_fig,)


@app.cell
def _(breakdown_fig):
    breakdown_fig("spacer")
    return


@app.cell
def _(mo):
    mo.md("""
    ## Does an extreme bbox aspect ratio predict OCR error?

    Some vision models degrade on very long/thin crops. Aspect ratio `w/h` isn't itself a good x-axis for this because
    a wide-short box and a narrow-tall have the same type of distortion. To avoid this issue we use
    `(w/h + h/w) / 2` .

    DPI itself is strongy correlated with OCR quality, as such we only use the 300 DPI example.
    """)
    return


@app.cell
def _(scored):
    scored["shape_metric"] = (
        scored["resized_w"] / scored["resized_h"] + scored["resized_h"] / scored["resized_w"]
    ) / 2
    return


@app.cell
def _(FIG_DIR, SSU_PAL, plt, scored, sns):
    d300 = scored[scored["dpi"] == 300]

    fig_shape, axes_shape = plt.subplots(1, 2, figsize=(11, 4.5))
    for _metric, _ax, _label in [("cer", axes_shape[0], "CER"), ("spacer", axes_shape[1], "SpACER")]:
        sns.scatterplot(data=d300, x="shape_metric", y=_metric, hue="ssu_type",
                        palette=SSU_PAL, s=30, alpha=0.6, ax=_ax, legend=(_ax is axes_shape[0]))
        _ax.set_title(f"{_label} vs shape metric (DPI 300)")
        _ax.set_xlabel("(w/h + h/w) / 2")
        _ax.set_ylim(-0.05, 2.0)
        _ax.set_ylabel(_label)
    fig_shape.tight_layout()
    fig_shape.savefig(FIG_DIR / "dpi_shape_scatter.pdf", bbox_inches="tight")
    #fig_shape.savefig(FIG_DIR / "dpi_shape_scatter.png", dpi=200, bbox_inches="tight")
    fig_shape
    return (d300,)


@app.cell
def _(d300, mo, pd):
    def spearman(a, b):
        return a.rank().corr(b.rank())

    rows = []
    for group_name, group in [("all", d300)] + [
        (t, d300[d300["ssu_type"] == t]) for t in d300["ssu_type"].unique()
    ]:
        rows.append(
            {
                "group": group_name,
                "n": len(group),
                "spearman(shape, cer)": spearman(group["shape_metric"], group["cer"]),
                "spearman(shape, spacer)": spearman(group["shape_metric"], group["spacer"]),
            }
        )

    mo.ui.table(pd.DataFrame(rows), page_size=10)
    return


@app.cell
def _(mo):
    mo.md("""
    **Reading this:** pooled across all SSU types there's a real
    correlation (~0.3–0.4) between the shape metric and error — but
    that's confounded, not causal: masthead crops are simultaneously
    the most extreme in aspect ratio (banner-shaped, mean ~13 vs ~1.6
    for ordinary columns) *and* independently harder to OCR (decorative
    blackletter type). Within `col`-type text — 351/425 of the dataset,
    where aspect ratios stay in a modest ~1–3 range — the correlation
    is ~0, and stays ~0 at every DPI level, not just 300. So for this
    dataset there's no evidence of a geometry-specific failure mode
    once you control for content type; the apparent effect in the
    pooled scatter is really a content-type effect wearing a geometry
    costume.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Outliers

    Rows with SpACER > 1, Mostly clustered
    at very low DPI as expected, plus one anomaly at DPI 300
    (`0006_p006` masthead), which pulled the mean error up for an otherwise very low error rate.
    """)
    return


@app.cell
def _(mo, scored):
    outliers = (
        scored[scored["spacer"] > 1][["page_id", "ssu_id", "dpi", "spacer", "cer"]]
        .sort_values("spacer", ascending=False)
    )
    outliers = outliers.reset_index().rename(columns={"index": "row_idx"})
    mo.ui.table(outliers, page_size=25)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Example browser

    type in the row index to show the example data
    """)
    return


@app.cell
def _(mo, scored):
    row_picker = mo.ui.number(
        start=0, stop=len(scored) - 1, step=1, value=0, label="row_idx"
    )
    row_picker
    return (row_picker,)


@app.cell
def _(Image, PROJECT_ROOT, mo, row_picker, scored):
    example = scored.iloc[row_picker.value]

    example_img = Image.open(PROJECT_ROOT / example["crop_path"])

    info = mo.md(
        f"""
        **{example['page_id']} / {example['ssu_id']}** — DPI {example['dpi']}
        ({example['ssu_type']}), {example_img.width}x{example_img.height}px  \n
        CER = {example['cer']:.4f}, SpACER = {example['spacer']:.4f}
        """
    )

    # No width/height set: image renders at its native pixel size, since
    # the whole point is comparing legibility across DPI levels -- a
    # forced display width would make every crop look the same size.
    image_panel = mo.image(example_img)

    gt_panel = mo.vstack([mo.md("**GT text**"), mo.md(example["gt_text"])])
    ocr_panel = mo.vstack([mo.md("**OCR text**"), mo.md(example["ocr_text"])])

    mo.vstack([info, image_panel, mo.hstack([gt_panel, ocr_panel], justify="start", gap=3)])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Aggregate table (overall)
    """)
    return


@app.cell
def _(dpi_levels, mo, scored):
    summary = (
        scored.groupby("dpi")
        .agg(
            cer_mean=("cer", "mean"),
            cer_median=("cer", "median"),
            spacer_mean=("spacer", "mean"),
            spacer_median=("spacer", "median"),
            count=("cer", "count"),
        )
        .reindex(dpi_levels)
        .reset_index()
    )
    mo.ui.table(summary, page_size=15)
    return


if __name__ == "__main__":
    app.run()
