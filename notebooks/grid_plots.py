# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "pyarrow",
#     "plotnine",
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
    import numpy as np
    import pandas as pd
    import plotnine as p9

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    TABLES = PROJECT_ROOT / "data" / "analysis" / "grid"
    FIG_DIR = PROJECT_ROOT / "data" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return FIG_DIR, TABLES, json, mo, np, p9, pd


@app.cell
def _(mo):
    mo.md(r"""
    # Sampling grid: the core plots

    Reads the tables built by `scripts/experiments/models/build_grid_tables.py`
    (re-run it after more stages download; it only rebuilds what changed). Every
    column is defined in that script's `COLUMNS` and in `build_info.json`.

    Errors are SpACER and CER on normalised text. **Page** errors pool a page's
    crops before scoring; means and medians are over pages.

    - *greedy*: T = 0, one pass.
    - *single pass at T*: every crop on a page uses the same sample index;
      averaged over the 20 samples, this is the expected error of one run at T.
    - *medoid-k*: k samples per crop at T, keep the sample with the lowest summed
      SpACER to the others. Uses no ground truth.
    - *repair*: greedy, but a crop flagged by the ground-truth-free rule (trigram
      repetition > τ, or the token cap) is resampled at T one sample at a time
      until a sample is not flagged, at most 5 times (if all 5 are flagged, the
      least repetitive is kept).
    - *clean medoid*: greedy, but a crop flagged by the same rule is replaced by
      the medoid of those of its k samples at T that are not themselves flagged.
    - *flagged medoid*: as clean medoid, but the medoid of all k samples, flagged
      or not.
    - *disagreement*: mean pairwise SpACER among the k samples of a crop.

    Change the settings in the next cell, or the column named in a plot's `aes`
    (e.g. `page_spacer_mean` → `page_cer_median`).
    """)
    return


@app.cell
def _():
    DPI_BAND = (230, 250)  # DPIs pooled in plots 2-4
    MAX_TEMP = 1.0  # leave out the T = 2 arm
    REPAIR_RULE = "trigram"  # loop rule of the greedy + repair line: "trigram" (crep) or "zlib" (zrep)
    REPAIR_TAU = 0.3  # threshold of that rule
    REPAIR_TEMP = 1  # temperature of the resamples
    REPAIR_K = 5  # samples in a flagged crop's pool, for the clean medoid line
    FAIL_CER = 0.1  # a crop whose kept output has CER above this counts as failed (AUROC)
    AUROC_K = 5  # samples whose disagreement is used in the AUROC plot
    MODEL_ORDER = ["olmOCR-2", "LightOnOCR-2", "DeepSeek-OCR-2"]
    return (
        AUROC_K,
        DPI_BAND,
        FAIL_CER,
        MAX_TEMP,
        MODEL_ORDER,
        REPAIR_K,
        REPAIR_RULE,
        REPAIR_TAU,
        REPAIR_TEMP,
    )


@app.cell
def _(MAX_TEMP, MODEL_ORDER, TABLES, json, pd):
    def load(name):
        df = pd.read_parquet(TABLES / f"{name}.parquet")
        df = df[df.temp <= MAX_TEMP]
        df["model"] = pd.Categorical(df.model, MODEL_ORDER)
        df["temperature"] = df.temp.map(lambda t: "greedy" if t == 0 else f"T={t:g}")
        return df

    info = json.loads((TABLES / "build_info.json").read_text())
    pages_single = load("pages_single")
    strategies = load("strategies")
    disagreement = load("disagreement")
    greedy_outputs = pd.read_parquet(TABLES / "outputs.parquet", filters=[("temp", "==", 0.0)])
    greedy_outputs["model"] = pd.Categorical(greedy_outputs.model, MODEL_ORDER)
    return disagreement, greedy_outputs, info, pages_single, strategies


@app.cell
def _(info, mo, pd):
    _cov = pd.Series(info["stages"]).rename("crops").rename_axis("stage").reset_index()
    _cov[["model", "dpi", "temp"]] = _cov.stage.str.split("|", expand=True)
    mo.vstack([
        mo.md(f"Crops scored per stage (tables built {info['built_at']}):"),
        _cov.pivot_table(index=["model", "temp"], columns="dpi", values="crops", aggfunc="first"),
    ])
    return


@app.cell
def _(FIG_DIR, p9):
    THEME = p9.theme_bw() + p9.theme(figure_size=(10, 3.6))

    def save_and_draw(plot, name):
        """Save the plot to FIG_DIR as a 300 dpi PNG and return the drawn figure."""
        plot.save(FIG_DIR / f"{name}.png", dpi=300, verbose=False)
        return plot.draw()

    def mean_and_median(df, by):
        """Mean and median over pages of page SpACER and page CER, per group."""
        out = df.groupby(by, observed=True)[["page_spacer", "page_cer"]].agg(["mean", "median"])
        out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
        return out.reset_index()

    return THEME, mean_and_median, save_and_draw


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Impact of DPI

    Error of a single pass, by DPI and temperature.
    """)
    return


@app.cell
def _(mean_and_median, pages_single):
    by_dpi = mean_and_median(pages_single, ["model", "dpi", "temperature"])
    by_dpi
    return (by_dpi,)


@app.cell
def _(THEME, by_dpi, p9, pd, save_and_draw):
    _d = by_dpi.melt(
        id_vars=["model", "dpi", "temperature"], value_vars=["page_cer_mean", "page_cer_median"],
        var_name="statistic", value_name="page_cer",
    )
    _d["statistic"] = pd.Categorical(_d.statistic.str.removeprefix("page_cer_"), ["mean", "median"])
    _plot = (
        p9.ggplot(_d, p9.aes("dpi", "page_cer", colour="temperature"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_grid("statistic ~ model")  # fixed scales: one y axis across all six facets
        + p9.scale_y_log10()
        + p9.labs(title = "Change in mean and median CER across the parameters" , x="DPI", y="page CER", colour="")
        + THEME
        + p9.theme(figure_size=(10, 6))
    )
    save_and_draw(_plot, "grid_dpi_cer")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Disagreement as a proxy for error

    Spearman correlation, across crops, between the disagreement of k samples and
    the error of the medoid they choose, pooling crops over the DPI band. Line:
    mean over random draws of k samples; band: their range.
    """)
    return


@app.cell
def _(DPI_BAND):
    DPI_BAND
    return


@app.cell
def _(DPI_BAND, disagreement):
    proxy = (
        disagreement[disagreement.dpi.between(*DPI_BAND)]
        .groupby(["model", "temperature", "k", "draw"], observed=True)
        .apply(lambda g: g[["medoid_crop_spacer", "medoid_crop_cer"]].corrwith(g.disagreement, method="spearman"))
        .reset_index()
        .groupby(["model", "temperature", "k"], observed=True)
        .agg(
            rho_spacer=("medoid_crop_spacer", "mean"),
            rho_spacer_min=("medoid_crop_spacer", "min"),
            rho_spacer_max=("medoid_crop_spacer", "max"),
            rho_cer=("medoid_crop_cer", "mean"),
            rho_cer_min=("medoid_crop_cer", "min"),
            rho_cer_max=("medoid_crop_cer", "max"),
        )
        .reset_index()
    )
    proxy
    return (proxy,)


@app.cell
def _(THEME, p9, proxy, save_and_draw):
    _plot = (
        p9.ggplot(proxy, p9.aes("k", "rho_cer", colour="temperature", fill="temperature"))
        + p9.geom_ribbon(p9.aes(ymin="rho_cer_min", ymax="rho_cer_max"), alpha=0.2, colour="none")
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~model")
        + p9.labs(x="samples k", y="Spearman ρ (disagreement, medoid CER)", colour="", fill="")
        + THEME
    )
    save_and_draw(_plot, "grid_disagreement_spearman")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2b. Disagreement as a failure detector

    Can the disagreement of `AUROC_K` samples pick out crops whose kept output
    (the medoid) has CER above `FAIL_CER`? AUROC is the chance that a randomly
    chosen failed crop disagrees more than a randomly chosen good one (0.5 =
    no better than chance). By DPI, so the decline at high resolution shows
    without faceting; mean over draws. The table gives the number of failed
    crops behind each point, since few failures make the AUROC noisy.
    """)
    return


@app.cell
def _(AUROC_K, FAIL_CER, disagreement):
    def auroc(score, positive):
        """Mann-Whitney AUROC; ties count half."""
        n_pos, n_neg = positive.sum(), (~positive).sum()
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        ranks = score.rank()
        return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    _d = disagreement[disagreement.k == AUROC_K].assign(failed=lambda d: d.medoid_crop_cer > FAIL_CER)
    detection = (
        _d.groupby(["model", "dpi", "temperature", "draw"], observed=True)
        .apply(lambda g: auroc(g.disagreement, g.failed))
        .rename("auroc")
        .reset_index()
        .groupby(["model", "dpi", "temperature"], observed=True)
        .auroc.mean()
        .reset_index()
    )
    failed_crops = (
        _d[_d.draw == 0]
        .groupby(["model", "temperature", "dpi"], observed=True)
        .failed.sum()
        .unstack("dpi")
    )
    failed_crops
    return (detection,)


@app.cell
def _(THEME, detection, p9):
    _plot = (
        p9.ggplot(detection, p9.aes("dpi", "auroc", colour="temperature"))
        + p9.geom_hline(yintercept=0.5, linetype="dotted", colour="grey")
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~model")
        + p9.labs(x="DPI", y="AUROC (disagreement → failed crop)", colour="")
        + THEME
    )

    _plot
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Mean against median

    Error of a single pass, pooled over the DPI band. Loops sit in the tail, so
    they move the mean and leave the median alone.
    """)
    return


@app.cell
def _(DPI_BAND, mean_and_median, pages_single):
    mean_median = (
        mean_and_median(pages_single[pages_single.dpi.between(*DPI_BAND)], ["model", "temp"])
        .melt(id_vars=["model", "temp"], var_name="measure", value_name="page_error")
    )
    mean_median[["metric", "statistic"]] = mean_median.measure.str.rsplit("_", n=1, expand=True)
    mean_median["metric"] = mean_median.metric.map({"page_spacer": "SpACER", "page_cer": "CER"})
    mean_median
    return (mean_median,)


@app.cell
def _(THEME, mean_median, p9):
    _plot = (
        p9.ggplot(mean_median, p9.aes("temp", "page_error", colour="statistic", linetype = 'metric'))
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_grid("~model", scales="free_y")
        + p9.scale_y_log10()
        + p9.labs(x="temperature (0 = greedy)", y="page error", colour="")
        + THEME
        + p9.theme(figure_size=(10, 5.5))
    )

    _plot
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Full resampling against greedy + clean medoid

    Error when every crop is sampled k times and the medoid kept. The dashed line
    is greedy with only the flagged crops replaced by their clean medoid
    (`REPAIR_K` samples at `REPAIR_TEMP`; flagged by the trigram rule at the build
    script's `TAU`). Pooled over the DPI band.
    """)
    return


@app.cell
def _(DPI_BAND, REPAIR_K, REPAIR_TEMP, mean_and_median, strategies):
    _band = strategies[strategies.dpi.between(*DPI_BAND)]
    full_resample = mean_and_median(_band[_band.strategy == "all_medoid"], ["model", "temperature", "k"])
    _clean = _band[(_band.strategy == "clean_medoid") & (_band.temp == REPAIR_TEMP) & (_band.k == REPAIR_K)]
    clean_repair = mean_and_median(_clean, ["model"])
    return clean_repair, full_resample


@app.cell
def _(THEME, clean_repair, full_resample, p9, save_and_draw):
    _error_type = "page_cer_mean"
    _plot = (
        p9.ggplot(full_resample, p9.aes("k", _error_type, colour="temperature"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.geom_hline(p9.aes(yintercept=_error_type), data=clean_repair, linetype="dashed")
        + p9.facet_wrap("~model")
        + p9.scale_y_log10()
        + p9.labs(title ="Mean error when using medoid sample for 240 DPI. Dashed line medoid repair", x="samples k (every crop resampled)", y="page CER mean", colour="")
        + THEME
    )
    save_and_draw(_plot, "grid_resample_vs_repair")
    return


@app.cell
def _(clean_repair):
    clean_repair
    return


@app.cell
def _(full_resample):
    full_resample
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4b. Choosing the repetition threshold τ

    The repair line uses τ = `REPAIR_TAU`. First the case for a threshold at all:
    the trigram repetition of greedy outputs against their CER, over the DPI
    band. Then the repair rerun for every τ (`TAUS` in the build script): the
    same τ decides which greedy crops are flagged and which resamples are
    accepted. τ = 1 leaves only the token cap. Mean and median page error over
    pages and sample orders, at `REPAIR_TEMP`; the dotted line is `REPAIR_TAU`.
    """)
    return


@app.cell
def _(DPI_BAND, REPAIR_TAU, THEME, greedy_outputs, p9):
    _plot = (
        p9.ggplot(greedy_outputs[greedy_outputs.dpi.between(*DPI_BAND)], p9.aes("crep", "crop_cer", colour="capped"))
        + p9.geom_point(alpha=0.3, size=0.8)
        + p9.geom_vline(xintercept=REPAIR_TAU, linetype="dotted")
        + p9.facet_wrap("~model")
        + p9.scale_y_sqrt()
        + p9.labs(x="trigram repetition of the greedy output", y="crop CER (sqrt scale)", colour="token cap")
        + THEME
    )

    _plot
    return


@app.cell
def _(DPI_BAND, REPAIR_RULE, mean_and_median, strategies):
    _repair = strategies[strategies.dpi.between(*DPI_BAND) & (strategies.strategy == "repair")]
    _by = ["model", "rule", "temperature", "temp", "tau"]
    rule_sweep = mean_and_median(_repair, _by).merge(
        _repair.groupby(_by, observed=True)[["calls_per_crop", "exhausted"]].mean().reset_index()
    )
    tau_sweep = rule_sweep[rule_sweep.rule == REPAIR_RULE]
    tau_sweep
    return rule_sweep, tau_sweep


@app.cell
def _(REPAIR_TAU, REPAIR_TEMP, THEME, p9, tau_sweep):
    _d = tau_sweep[tau_sweep.temp == REPAIR_TEMP].melt(
        id_vars=["model", "tau"], value_vars=["page_spacer_mean", "page_spacer_median", "page_cer_mean", "page_cer_median"],
        var_name="measure", value_name="page_error",
    )
    _d[["metric", "statistic"]] = _d.measure.str.rsplit("_", n=1, expand=True)
    _d["metric"] = _d.metric.map({"page_spacer": "SpACER", "page_cer": "CER"})
    _plot = (
        p9.ggplot(_d, p9.aes("tau", "page_error", colour="statistic", linetype="metric"))
        + p9.geom_vline(xintercept=REPAIR_TAU, linetype="dotted", colour="grey")
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~model", scales="free_y")
        + p9.scale_y_log10()
        + p9.labs(x="repetition threshold τ (1 = token cap only)", y="page error, greedy + repair", colour="", linetype="")
        + THEME
        + p9.theme(figure_size=(10, 4.5))
    )

    _plot
    return


@app.cell
def _(REPAIR_TAU, THEME, p9, tau_sweep):
    _plot = (
        p9.ggplot(tau_sweep, p9.aes("tau", "calls_per_crop", colour="temperature"))
        + p9.geom_vline(xintercept=REPAIR_TAU, linetype="dotted", colour="grey")
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~model", scales="free_y")
        + p9.labs(x="repetition threshold τ (1 = token cap only)", y="OCR calls per crop", colour="")
        + THEME
    )

    _plot
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4c. Trigram rule against zlib rule

    The two loop rules' thresholds are on different scales, so they are compared
    by what they buy: page error of greedy + repair against OCR calls per crop,
    one point per threshold (`TAUS` and `ZTAUS` in the build script), at
    `REPAIR_TEMP`, over the DPI band. The zlib rule scores excess
    compressibility (`zrep`): the compression ratio filter of the LightOnOCR
    paper, less the compressibility of clean text of the same length. Lower
    and further left is better.
    """)
    return


@app.cell
def _():
    return


@app.cell
def _(REPAIR_TEMP, THEME, p9, rule_sweep):
    _plot = (
        p9.ggplot(rule_sweep[rule_sweep.temp == REPAIR_TEMP], p9.aes("calls_per_crop", "page_cer_mean", colour="rule"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~model", scales="free")
        + p9.labs(x="OCR calls per crop", y="mean page CER, greedy + repair", colour="loop rule")
        + THEME
    )
    _plot
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4d. Which loop repair to recommend

    Four strategies, over the DPI band. Only 2 resamples every crop; the others keep
    greedy and replace only flagged crops (trigram rule at the build script's `TAU`).

    1. *repair*: the first of the k samples that is not flagged.
    2. *full medoid*: k samples of every crop, keep the medoid.
    3. *clean medoid*: drop the flagged samples, keep the medoid of the rest.
    4. *flagged medoid*: keep the medoid of all k samples, flagged or not.

    Strategies 1, 3 and 4 choose from the same pools (`POOL_DRAWS` draws in the build
    script); 2 has `N_DRAWS` draws. `calls_per_crop` counts OCR requests if samples
    are drawn on demand, greedy included, and is 1 + the pool size for every strategy
    but 2 if every crop already has a pool. `still_flagged` is the share of crops
    whose kept sample is flagged. The second table is the paired page difference of
    strategy 3 from strategy 1 (negative favours 3), at each temperature and pool
    size, with a 95% bootstrap interval over pages.
    """)
    return


@app.cell
def _(DPI_BAND, mean_and_median, np, pd, strategies):
    _names = {
        "repair_pool": "1 repair", "all_medoid": "2 full medoid",
        "clean_medoid": "3 clean medoid", "flagged_medoid": "4 flagged medoid",
    }
    _s = strategies[strategies.dpi.between(*DPI_BAND) & strategies.strategy.isin(_names)]
    _s = _s.assign(strategy=_s.strategy.map(_names))
    _by = ["model", "temperature", "strategy", "k"]
    repair_choice = (
        mean_and_median(_s, _by)
        .drop(columns=["page_spacer_mean", "page_spacer_median"])
        .merge(_s.groupby(_by, observed=True).agg(
            calls_per_crop=("calls_per_crop", "mean"), still_flagged=("exhausted", "mean")
        ).reset_index())
    )

    _pages = _s.groupby(["model", "temperature", "k", "strategy", "dpi", "page_id"], observed=True).page_cer.mean()
    _rng = np.random.default_rng(0)
    _rows = []
    for (_m, _t, _k), _g in _pages.groupby(["model", "temperature", "k"], observed=True):
        _w = _g.unstack("strategy")
        if "3 clean medoid" not in _w:
            continue
        _x = (_w["3 clean medoid"] - _w["1 repair"]).to_numpy()
        _idx = _rng.integers(len(_x), size=(10_000, len(_x)))
        _rows.append({
            "model": _m, "temperature": _t, "k": _k, "mean_diff": _x.mean(),
            **dict(zip(["lo", "hi"], np.quantile(_x[_idx].mean(axis=1), [0.025, 0.975]))),
            "pages_better": (_x < -1e-12).sum(), "pages_worse": (_x > 1e-12).sum(),
        })
    repair_paired = pd.DataFrame(_rows)
    return repair_choice, repair_paired


@app.cell
def _(mo, repair_choice, repair_paired):
    mo.vstack([repair_choice, repair_paired])
    return


@app.cell
def _(
    DPI_BAND,
    MODEL_ORDER,
    REPAIR_K,
    REPAIR_TEMP,
    mean_and_median,
    mo,
    pages_single,
    repair_choice,
):
    _names = {
        "1 repair": "First clean sample",
        "4 flagged medoid": "Plain medoid",
        "3 clean medoid": "Clean medoid",
        "2 full medoid": "Medoid of every crop",
    }
    _t = repair_choice[
        (repair_choice.k == REPAIR_K) & (repair_choice.temperature == f"T={REPAIR_TEMP:g}")
    ].set_index(["strategy", "model"])
    _greedy = pages_single[pages_single.dpi.between(*DPI_BAND) & (pages_single.temp == 0)]
    _tables = {
        "No repair": mean_and_median(_greedy, ["model"]).set_index("model"),
        **{_label: _t.xs(_s, level="strategy") for _s, _label in _names.items()},
    }
    _rows = [
        " & ".join([_label] + [
            f"{_d.loc[_m, _c]:.3f}" for _m in MODEL_ORDER for _c in ["page_cer_mean", "page_cer_median"]
        ]) + r" \\"
        for _label, _d in _tables.items()
    ]
    _header = " & ".join([""] + [rf"\multicolumn{{2}}{{c}}{{{_m}}}" for _m in MODEL_ORDER]) + r" \\"
    loop_repair_latex = "\n".join([
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        _header,
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"Strategy & Mean & Median & Mean & Median & Mean & Median \\",
        r"\midrule",
        *_rows,
        r"\bottomrule",
        r"\end{tabular}",
    ])
    mo.md(f"```latex\n{loop_repair_latex}\n```")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Calibration: from disagreement to an error estimate

    What the corpus estimate would use: olmOCR at 200 DPI, crops binned by the
    disagreement of their `AUROC_K` samples (equal-count bins per temperature),
    against the CER of the kept output (the medoid). On the corpus, a region's
    disagreement places it in a bin, and that bin's mean CER is its estimated
    error. All draws of k samples are pooled.
    """)
    return


@app.cell
def _(AUROC_K, FAIL_CER, disagreement, pd):
    CAL_MODEL = "olmOCR-2"
    CAL_DPI = 200
    N_BINS = 4

    _d = disagreement[
        (disagreement.model == CAL_MODEL) & (disagreement.dpi == CAL_DPI) & (disagreement.k == AUROC_K)
    ].copy()
    # Equal-count bins within each temperature; ties at zero disagreement can merge bins.
    _d["bin"] = _d.groupby("temperature").disagreement.transform(
        lambda x: pd.qcut(x.rank(method="first"), N_BINS, labels=False)
    )
    calibration = (
        _d.groupby(["temperature", "bin"], observed=True)
        .agg(
            crops=("crop_id", "size"),
            disagreement=("disagreement", "mean"),
            cer_mean=("medoid_crop_cer", "mean"),
            cer_median=("medoid_crop_cer", "median"),
            failed_share=("medoid_crop_cer", lambda x: (x > FAIL_CER).mean()),
        )
        .reset_index()
    )
    calibration
    return CAL_DPI, CAL_MODEL, N_BINS, calibration


@app.cell
def _(THEME, calibration, p9):
    _plot = (
        p9.ggplot(calibration[calibration['temperature']!='T=0.1'], p9.aes("disagreement", "cer_mean", colour="temperature"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.scale_x_log10()
        + p9.scale_y_log10()
        + p9.labs(x="mean disagreement in bin (SpACER)", y="mean CER of the kept output", colour="")
        + THEME
        + p9.theme(figure_size=(6, 4))
    )

    _plot
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Is the GT-free error estimate right? Repeated 5-fold cross-validation

    The calibration of section 5 is fitted on some pages and used to predict the
    error of others from disagreement alone, as it would be on the corpus.

    Each repeat takes a fresh random draw of `AUROC_K` samples per crop and splits
    the pages (never single crops: crops of a page share print quality) into
    `N_FOLDS` folds. For each fold, equal-count disagreement bins and each bin's
    two rates per output character, edits and reference characters, are fitted
    on the other folds' pages. A held-out crop's expected edits and expected
    reference length are its bin's rates × its output length, so prediction needs
    no GT, as on the corpus. Page and corpus CER are summed expected edits over
    summed expected reference length.
    """)
    return


@app.cell
def _(AUROC_K, CAL_DPI, CAL_MODEL, N_BINS, disagreement, np, pd):
    CV_TEMP = 0.8
    N_REPEATS = 20
    N_FOLDS = 10

    cv_data = disagreement[
        (disagreement.model == CAL_MODEL)
        & (disagreement.dpi == CAL_DPI)
        & (disagreement.k == AUROC_K)
        & (disagreement.temp == CV_TEMP)
    ].assign(edits=lambda d: d.medoid_crop_cer * d.gt_chars)

    def fit(train):
        """Equal-count bin edges on the training disagreement, and each bin's edits and
        reference characters per output character."""
        edges = np.unique(np.quantile(train.disagreement, np.linspace(0, 1, N_BINS + 1)[1:-1]))
        sums = train.groupby(np.digitize(train.disagreement, edges))[["edits", "gt_chars", "medoid_out_chars"]].sum()
        total = train[["edits", "gt_chars", "medoid_out_chars"]].sum()
        return edges, sums.div(sums.medoid_out_chars, axis=0), total / total.medoid_out_chars

    def predict(test, edges, rates, overall):
        """Expected edits and reference characters per test crop, from its output length alone."""
        bin_rates = rates.reindex(np.digitize(test.disagreement, edges)).fillna(overall)
        out_chars = test.medoid_out_chars.to_numpy()
        return bin_rates.edits.to_numpy() * out_chars, bin_rates.gt_chars.to_numpy() * out_chars

    def run_cv(data):
        """Held-out crops of every repeat, with predicted edits and reference characters, and
        the constant baseline's: the training folds' pooled rates for every crop, so every
        page is predicted the training CER and disagreement is ignored."""
        rng = np.random.default_rng(0)
        pages = data.page_id.unique()
        held_out = []
        for r in range(N_REPEATS):
            d = data[data.draw == rng.integers(data.draw.max() + 1)]
            fold = dict(zip(rng.permutation(pages), np.arange(len(pages)) % N_FOLDS))
            d = d.assign(fold=d.page_id.map(fold))
            for f in range(N_FOLDS):
                train, test = d[d.fold != f], d[d.fold == f]
                edges, rates, overall = fit(train)
                edits, ref = predict(test, edges, rates, overall)
                held_out.append(test.assign(
                    repeat=r, predicted_edits=edits, predicted_ref=ref,
                    constant_edits=overall.edits * test.medoid_out_chars,
                    constant_ref=overall.gt_chars * test.medoid_out_chars,
                ))
        return pd.concat(held_out, ignore_index=True)

    def page_cer(cv):
        """Measured, predicted and constant-baseline CER per page, held-out predictions
        averaged over repeats."""
        sums = cv.groupby(["repeat", "page_id"])[
            ["edits", "gt_chars", "predicted_edits", "predicted_ref", "constant_edits", "constant_ref"]
        ].sum()
        return (
            sums.assign(
                measured=sums.edits / sums.gt_chars,
                predicted=sums.predicted_edits / sums.predicted_ref,
                constant=sums.constant_edits / sums.constant_ref,
            )
            .groupby("page_id")[["measured", "predicted", "constant"]].mean()
            .reset_index()
        )

    cv = run_cv(cv_data)
    return cv, page_cer, run_cv


@app.cell
def _(cv, page_cer, pd):
    def cer(df):
        return pd.Series({
            "measured": df.edits.sum() / df.gt_chars.sum(),
            "predicted": df.predicted_edits.sum() / df.predicted_ref.sum(),
        })

    corpus_cv = cv.groupby("repeat").apply(cer)
    page_cv = page_cer(cv)

    corpus_summary = corpus_cv.quantile([0.025, 0.5, 0.975]).T.rename(columns=lambda q: f"q{q:g}")
    corpus_summary["mean"] = corpus_cv.mean()
    page_summary = pd.Series({
        "mean page CER, measured": page_cv.measured.mean(),
        "mean page CER, predicted": page_cv.predicted.mean(),
        "median page CER, measured": page_cv.measured.median(),
        "median page CER, predicted": page_cv.predicted.median(),
        "page-level Spearman (predicted, measured)": page_cv[["predicted", "measured"]].corr("spearman").iloc[0, 1],
        "mean absolute page error": (page_cv.predicted - page_cv.measured).abs().mean(),
    }).rename("value").to_frame()
    return corpus_summary, page_cv, page_summary


@app.cell
def _(corpus_summary, mo, page_summary):
    mo.vstack([
        mo.md("**Corpus CER across repeats** (each repeat: fresh draw of samples, fresh page folds)"),
        corpus_summary,
        mo.md("**Per page**, held-out predictions averaged over repeats"),
        page_summary,
    ])
    return


@app.cell
def _(THEME, p9, page_cv):
    _plot = (
        p9.ggplot(page_cv, p9.aes("measured", "predicted"))
        + p9.geom_abline(slope=1, intercept=0, linetype="dashed", colour="grey")
        + p9.geom_point()
        + p9.labs(x="measured page CER", y="predicted page CER (from disagreement, held out)")
        + THEME
        + p9.theme(figure_size=(5, 5))
    )

    _plot
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Page-level prediction across models, DPIs and temperatures

    The cross-validation of section 6 repeated for every model, DPI and
    temperature, with `AUROC_K` samples: the held-out Spearman correlation between
    predicted and measured page CER. The table also gives the mean absolute page
    error (`mae`), that of a constant baseline predicting the training folds' CER
    for every page (`mae_constant`), and the relative error reduction
    100 × (1 − mae / mae_constant), in percent, with a 95% bootstrap interval over
    pages (`error_reduction_lo`, `error_reduction_hi`).

    The same held-out predictions are also scored per region (crop): `level` is
    `region` or `page`. Region intervals resample pages too, each page bringing
    all its crops.
    """)
    return


@app.cell
def _(AUROC_K, disagreement, np, page_cer, pd, run_cv):
    N_BOOT = 2000

    def crop_cer(cv):
        """Measured, predicted and constant-baseline CER per crop, held-out predictions averaged
        over repeats. Crops never given any output have no predicted CER and are dropped."""
        return (
            cv.assign(
                measured=cv.medoid_crop_cer,
                predicted=cv.predicted_edits / cv.predicted_ref,
                constant=cv.constant_edits / cv.constant_ref,
            )
            .groupby(["page_id", "crop_id"])[["measured", "predicted", "constant"]].mean()
            .dropna()
            .reset_index()
        )

    def error_reduction_interval(units, seed=0):
        """95% percentile bootstrap interval of the relative error reduction (%), resampling pages with replacement
        (each unit keeps its own prediction and baseline; at region level a page brings all its crops)."""
        per_page = (
            units.assign(
                err=(units.predicted - units.measured).abs(),
                err_constant=(units.constant - units.measured).abs(),
            )
            .groupby("page_id")[["err", "err_constant"]].sum()
        )
        err, err_constant = per_page.err.to_numpy(), per_page.err_constant.to_numpy()
        idx = np.random.default_rng(seed).integers(len(per_page), size=(N_BOOT, len(per_page)))
        reduction = 100 * (1 - err[idx].sum(axis=1) / err_constant[idx].sum(axis=1))
        return np.nanquantile(reduction, [0.025, 0.975])

    _rows = []
    for (_model, _dpi, _temperature), _g in disagreement[disagreement.k == AUROC_K].groupby(
        ["model", "dpi", "temperature"], observed=True
    ):
        _cv = run_cv(_g.assign(edits=_g.medoid_crop_cer * _g.gt_chars))
        for _level, _units in [("region", crop_cer(_cv)), ("page", page_cer(_cv))]:
            _rows.append({
                "model": _model, "dpi": _dpi, "temperature": _temperature, "level": _level,
                "spearman": _units[["predicted", "measured"]].corr("spearman").iloc[0, 1],
                "mae": (_units.predicted - _units.measured).abs().mean(),
                "mae_constant": (_units.constant - _units.measured).abs().mean(),
                **dict(zip(["error_reduction_lo", "error_reduction_hi"], error_reduction_interval(_units))),
            })
    # Relative error reduction: 0% = no better than predicting the training CER for every unit, 100% = perfect.
    level_sweep = pd.DataFrame(_rows).assign(
        model=lambda d: pd.Categorical(d.model, disagreement.model.cat.categories),
        level=lambda d: pd.Categorical(d.level, ["region", "page"]),
        error_reduction=lambda d: 100 * (1 - d.mae / d.mae_constant),
    )
    page_sweep = level_sweep[level_sweep.level == "page"].drop(columns="level")
    level_sweep
    return N_BOOT, error_reduction_interval, level_sweep


@app.cell
def _(AUROC_K, THEME, level_sweep, p9, save_and_draw):
    _dodge = p9.position_dodge(width=12)  # the temperatures sit side by side at each DPI, so their bars stay apart
    _plot = (
        p9.ggplot(level_sweep, p9.aes("dpi", "error_reduction", colour="temperature"))
        + p9.geom_hline(yintercept=0, linetype="dotted", colour="grey")
        #+ p9.geom_errorbar(p9.aes(ymin="error_reduction_lo", ymax="error_reduction_hi"), width=0, position=_dodge)
        + p9.geom_line(position=_dodge)
        + p9.geom_point(position=_dodge)
        + p9.facet_grid("level ~ model")
        + p9.labs(title = 'Reduction in CER estimation MAE', x="DPI", y=f"MAE reduction over baseline (%), k = {AUROC_K}", colour="")
        + THEME
        + p9.theme(figure_size=(10, 6))
    )
    save_and_draw(_plot, "grid_level_error_reduction")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### 7a. The same with SpACER predicting SpACER

    The cross-validation of section 7 with each crop's error measured by SpACER
    against GT instead of CER: a bin's rate is SpACER errors (SpACER times GT
    length, which adds up over crops) per output character. Disagreement is SpACER
    in both. Saved as `grid_level_error_reduction_spacer.png`; the CER figure above
    is unchanged.
    """)
    return


@app.cell
def _(AUROC_K, disagreement, error_reduction_interval, page_cer, pd, run_cv):
    _rows = []
    for (_model, _dpi, _temperature), _g in disagreement[disagreement.k == AUROC_K].groupby(
        ["model", "dpi", "temperature"], observed=True
    ):
        # run_cv and page_cer read `edits`; here they are SpACER errors, so page values are page SpACER.
        _cv = run_cv(_g.assign(edits=_g.medoid_crop_spacer * _g.gt_chars))
        _crops = (
            _cv.assign(
                measured=_cv.medoid_crop_spacer,
                predicted=_cv.predicted_edits / _cv.predicted_ref,
                constant=_cv.constant_edits / _cv.constant_ref,
            )
            .groupby(["page_id", "crop_id"])[["measured", "predicted", "constant"]].mean()
            .dropna()
            .reset_index()
        )
        for _level, _units in [("region", _crops), ("page", page_cer(_cv))]:
            _rows.append({
                "model": _model, "dpi": _dpi, "temperature": _temperature, "level": _level,
                "spearman": _units[["predicted", "measured"]].corr("spearman").iloc[0, 1],
                "mae": (_units.predicted - _units.measured).abs().mean(),
                "mae_constant": (_units.constant - _units.measured).abs().mean(),
                **dict(zip(["error_reduction_lo", "error_reduction_hi"], error_reduction_interval(_units))),
            })
    level_sweep_spacer = pd.DataFrame(_rows).assign(
        model=lambda d: pd.Categorical(d.model, disagreement.model.cat.categories),
        level=lambda d: pd.Categorical(d.level, ["region", "page"]),
        error_reduction=lambda d: 100 * (1 - d.mae / d.mae_constant),
    )
    level_sweep_spacer
    return (level_sweep_spacer,)


@app.cell
def _(AUROC_K, THEME, level_sweep_spacer, p9, save_and_draw):
    _dodge = p9.position_dodge(width=12)
    _plot = (
        p9.ggplot(level_sweep_spacer, p9.aes("dpi", "error_reduction", colour="temperature"))
        + p9.geom_hline(yintercept=0, linetype="dotted", colour="grey")
        + p9.geom_line(position=_dodge)
        + p9.geom_point(position=_dodge)
        + p9.facet_grid("level ~ model")
        + p9.labs(title="Reduction in SpACER estimation MAE", x="DPI", y=f"MAE reduction over baseline (%), k = {AUROC_K}", colour="")
        + THEME
        + p9.theme(figure_size=(10, 6))
    )
    save_and_draw(_plot, "grid_level_error_reduction_spacer")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### 7b. Does the calibration transfer to predicted masks?

    Sections 6 and 7 fit and test the calibration on GT crops. The dataset is read
    from regions cut by the layout model, so the test is repeated with those
    regions. The setting is the dataset's: olmOCR-2, 240 DPI, T = 1, k = 5, and the
    dataset's text, greedy output with clean medoid repair, from
    `data/production_240_frames/calibration_crops.parquet` (written by
    `scripts/pipeline/build_calibration_240.py`). Numbers therefore differ a little
    from section 7, which scores the medoid.

    Each repeat draws one sample set per GT crop and splits the 49 GT pages into
    folds. Bins are fitted on the training pages' GT crops, with the dataset's bin
    rule, and the held-out pages are predicted twice from the same fit:

    - **GT crops**: the held-out pages' own GT crops. Measured per crop, summed.
    - **Predicted masks**: the production regions of the same pages (tables left out,
      as the GT never transcribed them). Production regions do not match GT crops
      one to one, so the measured error is per page: CER with regions sorted into
      GT order, and SpACER on the whole page.

    Page SpACER lets a character missing in one region cancel one extra in another;
    the calibration adds up errors per region, where nothing cancels. The factor
    between the two, measured on the GT crops' own output, is in the table caption.
    """)
    return


@app.cell
def _(N_BOOT, mo, np, pd):
    from pathlib import Path as _Path

    _D = _Path(__file__).resolve().parent.parent / "data" / "production_240_frames"
    _crops = pd.read_parquet(_D / "calibration_crops.parquet")
    _check = pd.read_parquet(_D / "page_check.parquet", columns=["gt_page", "page_id", "gt_chars", "cer", "spacer"])
    _final = pd.read_parquet(_D / "final_dataset.parquet", columns=["page_id", "label", "disagreement", "norm_chars"])
    _cancel = __import__("json").loads((_D / "cer_estimates.json").read_text())["spacer_cancellation"]

    # As scripts/pipeline/build_calibration_240.py: bin rule, folds, repeats and seed,
    # so the predicted-mask rows reproduce its `transfer_cer` and `transfer_spacer`.
    _QUANTILES, _FOLDS, _REPEATS = [0.25, 0.5, 0.75, 0.9, 0.97], 10, 20
    _ERR = {"CER": "edits", "SpACER": "spacer_errors"}

    def _fit(train, err):
        _cols = [err, "gt_chars", "kept_chars"]
        _edges = np.unique(np.quantile(train.disagreement, _QUANTILES))
        _edges = _edges[_edges > 0]
        _s = train.groupby(np.digitize(train.disagreement, _edges))[_cols].sum().reindex(range(len(_edges) + 1))
        _total = train[_cols].sum()
        _rates = _s.fillna(_total).div(_s.kept_chars.fillna(_total.kept_chars), axis=0)
        return _edges, _rates[err].to_numpy(), _rates.gt_chars.to_numpy(), _total[err] / _total.gt_chars

    def _predict(edges, err_rate, ref_rate, disagreement, chars):
        _b = np.digitize(disagreement, edges)
        return (err_rate[_b] * chars).sum(), (ref_rate[_b] * chars).sum()

    _prod = _final[~_final.label.isin(["table"])].merge(_check[["page_id", "gt_page"]], on="page_id")
    _prod_by = dict(tuple(_prod.groupby("gt_page")))
    _pages = _check.gt_page.to_numpy()
    _rng = np.random.default_rng(1)
    _rows = []
    for _r in range(_REPEATS):
        _drawn = _crops[_crops.draw == _rng.integers(_crops.draw.max() + 1)]
        _fold = dict(zip(_rng.permutation(_pages), np.arange(len(_pages)) % _FOLDS))
        _drawn_by = dict(tuple(_drawn.groupby("page_id")))
        for _f in range(_FOLDS):
            _test = [p for p in _pages if _fold[p] == _f]
            _train = _drawn[~_drawn.page_id.isin(_test)]
            for _metric, _err in _ERR.items():
                _edges, _er, _rr, _const = _fit(_train, _err)
                for _p in _test:
                    _g = _drawn_by[_p]
                    _pe, _pr = _predict(_edges, _er, _rr, _g.disagreement, _g.kept_chars.to_numpy())
                    _rows.append({"repeat": _r, "page": _p, "metric": _metric, "tested_on": "GT crops",
                                  "pred_err": _pe, "pred_ref": _pr, "meas_err": _g[_err].sum(),
                                  "meas_ref": _g.gt_chars.sum(), "constant": _const})
                    _m = _prod_by[_p]
                    _pe, _pr = _predict(_edges, _er, _rr, _m.disagreement, _m.norm_chars.to_numpy())
                    _rows.append({"repeat": _r, "page": _p, "metric": _metric, "tested_on": "Predicted masks",
                                  "pred_err": _pe, "pred_ref": _pr, "meas_err": np.nan, "meas_ref": np.nan,
                                  "constant": _const})
    _cv = pd.DataFrame(_rows)

    # Measured error of the predicted masks is per page, from the page check.
    _meas = _check.set_index("gt_page")
    _is_mask = _cv.tested_on == "Predicted masks"
    _col = _cv.metric.map({"CER": "cer", "SpACER": "spacer"})
    _cv.loc[_is_mask, "meas_ref"] = _cv.loc[_is_mask, "page"].map(_meas.gt_chars).to_numpy()
    _cv.loc[_is_mask, "meas_err"] = [
        _meas.at[p, c] * _meas.at[p, "gt_chars"] for p, c in zip(_cv.loc[_is_mask, "page"], _col[_is_mask])
    ]

    _out = []
    for (_t, _metric), _g in _cv.groupby(["tested_on", "metric"]):
        _per_repeat = _g.groupby("repeat")[["pred_err", "pred_ref", "meas_err", "meas_ref"]].sum()
        _pg = _g.groupby("page").agg(pred_err=("pred_err", "sum"), pred_ref=("pred_ref", "sum"),
                                      meas_err=("meas_err", "first"), meas_ref=("meas_ref", "first"),
                                      constant=("constant", "mean"))
        _pg = _pg.assign(predicted=_pg.pred_err / _pg.pred_ref, measured=_pg.meas_err / _pg.meas_ref)
        _err, _err_c = (_pg.predicted - _pg.measured).abs(), (_pg.constant - _pg.measured).abs()
        _idx = np.random.default_rng(0).integers(len(_pg), size=(N_BOOT, len(_pg)))
        _red = 1 - _err.to_numpy()[_idx].sum(1) / _err_c.to_numpy()[_idx].sum(1)
        _out.append({
            "Metric": _metric, "Tested on": _t,
            "Pooled predicted": (_per_repeat.pred_err / _per_repeat.pred_ref).mean(),
            "Pooled measured": (_per_repeat.meas_err / _per_repeat.meas_ref).mean(),
            "Page MAE": _err.mean(),
            "Baseline page MAE": _err_c.mean(),
            "Error reduction": 1 - _err.mean() / _err_c.mean(),
            "Low": np.quantile(_red, 0.025), "High": np.quantile(_red, 0.975),
        })
    transfer_table = pd.DataFrame(_out).sort_values(["Metric", "Tested on"], ignore_index=True)

    def _pc(x):
        return f"{100 * x:.2f}\\%"

    _lines = "\n".join(
        f"{r['Metric']} & {r['Tested on']} & {_pc(r['Pooled predicted'])} & {_pc(r['Pooled measured'])} & "
        f"{_pc(r['Page MAE'])} & {_pc(r['Baseline page MAE'])} & "
        f"{100 * r['Error reduction']:.0f}\\% [{100 * r['Low']:.0f}, {100 * r['High']:.0f}] \\\\"
        for _, r in transfer_table.iterrows()
    )
    transfer_latex = "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Metric & Tested on & Pooled predicted & Pooled measured & Page MAE & Baseline page MAE & Error reduction [95\% CI] \\",
        r"\midrule",
        _lines,
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{}}",
        r"\label{tab:calibration_transfer}",
        r"\end{table}",
    ])
    mo.vstack([
        mo.ui.table(
            transfer_table.assign(**{
                c: (100 * transfer_table[c]).round(2)
                for c in ["Pooled predicted", "Pooled measured", "Page MAE", "Baseline page MAE", "Error reduction", "Low", "High"]
            }),
            selection=None, pagination=False,
        ),
        mo.md(f"```latex\n{transfer_latex}\n```"),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Do long regions loop more?

    A read loops when the repair rule would flag it: `REPAIR_RULE` score above
    `REPAIR_TAU`, or the token cap. Capped outputs are loops, not long faithful
    transcriptions: almost all have CER > 0.5 and run to many times their GT
    length. Regions are split at the median GT length in characters (a region
    is the same paragraph at every DPI); the rate is the share of reads that
    loop, pooled over DPI and temperature. Interval and two-sided p for the
    long/short ratio are a page bootstrap. The plot shows the rate over GT
    length quintiles.
    """)
    return


@app.cell
def _(MAX_TEMP, MODEL_ORDER, REPAIR_RULE, REPAIR_TAU, TABLES, mo, np, pd):
    N_LOOP_BOOT = 10_000
    _o = pd.read_parquet(
        TABLES / "outputs.parquet", columns=["model", "dpi", "temp", "crop_id", "page_id", "crep", "zrep", "capped", "gt_chars"]
    )
    _o = _o[_o.temp <= MAX_TEMP]
    _o["loop"] = _o.capped | (_o[{"trigram": "crep", "zlib": "zrep"}[REPAIR_RULE]] > REPAIR_TAU)
    _o["region"] = _o.crop_id.str.replace(r"_dpi\d+$", "", regex=True)
    _len = _o.drop_duplicates("region").set_index("region").gt_chars
    loop_median = _len.median()
    _o["long"] = _o.region.map(_len) > loop_median
    _o["quintile"] = _o.region.map(pd.qcut(_len.rank(method="first"), 5, labels=False))
    loop_reads = _o

    _pages = np.sort(_o.page_id.unique())
    _w = np.random.default_rng(0).multinomial(len(_pages), np.full(len(_pages), 1 / len(_pages)), size=N_LOOP_BOOT)
    _rows = []
    for _m in MODEL_ORDER:
        _g = _o[_o.model == _m].groupby(["page_id", "long"]).loop.agg(["sum", "size"]).unstack("long", fill_value=0).reindex(_pages, fill_value=0)
        _rate = {h: _g["sum", h].to_numpy() for h in (False, True)}
        _n = {h: _g["size", h].to_numpy() for h in (False, True)}
        _short, _long = _rate[False].sum() / _n[False].sum(), _rate[True].sum() / _n[True].sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            _ratio = ((_w @ _rate[True]) / (_w @ _n[True])) / ((_w @ _rate[False]) / (_w @ _n[False]))
        _lr = np.log(_ratio[np.isfinite(_ratio) & (_ratio > 0)])
        _rows.append({
            "model": _m, "short % loops": 100 * _short, "long % loops": 100 * _long, "ratio": _long / _short,
            "lo": np.exp(np.percentile(_lr, 2.5)), "hi": np.exp(np.percentile(_lr, 97.5)),
            "p": min(1.0, 2 * min((_lr <= 0).mean(), (_lr >= 0).mean())),
        })
    loop_length = pd.DataFrame(_rows)
    mo.vstack([
        mo.md(f"**{len(_len):,} regions** split at the median of {loop_median:g} GT characters; {len(_o):,} reads."),
        loop_length.round(2).assign(p=loop_length.p.round(4)),
    ])
    return (loop_reads,)


@app.cell
def _(mo):
    mo.md(r"""
    The pooled ratio can hide a length effect that changes with DPI, so the table
    below splits greedy reads by DPI. LightOnOCR-2's pooled ratio of about 1 is
    such a case: long regions loop more at low DPI, short regions at high DPI.
    `short loops` and `long loops` count the looping reads behind each rate; where
    they are small the ratio means little.
    """)
    return


@app.cell
def _(MODEL_ORDER, loop_reads, pd):
    _g = (
        loop_reads[loop_reads.temp == 0]
        .assign(model=lambda d: pd.Categorical(d.model, MODEL_ORDER))
        .groupby(["model", "dpi", "long"], observed=True)
        .loop.agg(["sum", "mean"])
        .unstack("long", fill_value=0)
    )
    loop_length_by_dpi = pd.DataFrame({
        "short loops": _g["sum", False],
        "long loops": _g["sum", True],
        "short % loops": 100 * _g["mean", False],
        "long % loops": 100 * _g["mean", True],
    }).assign(ratio=lambda d: d["long % loops"] / d["short % loops"]).round(2).reset_index()
    loop_length_by_dpi
    return


@app.cell
def _(MODEL_ORDER, THEME, loop_reads, p9, pd, save_and_draw):
    _d = (
        loop_reads.groupby(["model", "temp", "quintile"]).agg(loops=("loop", "mean"), gt_chars=("gt_chars", "median"))
        .reset_index()
        .assign(
            loops=lambda d: 100 * d.loops,
            model=lambda d: pd.Categorical(d.model, MODEL_ORDER),
            temperature=lambda d: d.temp.map(lambda t: "greedy" if t == 0 else f"T={t:g}"),
        )
    )
    _plot = (
        p9.ggplot(_d, p9.aes("gt_chars", "loops", colour="temperature"))
        + p9.geom_line()
        + p9.geom_point()
        + p9.facet_wrap("~model")
        + p9.scale_x_log10()
        + p9.labs(x="median GT characters of the length quintile", y="% of reads that loop", colour="")
        + THEME
    )
    save_and_draw(_plot, "grid_loops_by_length")
    return


if __name__ == "__main__":
    app.run()
