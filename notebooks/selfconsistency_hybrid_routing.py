# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "numpy",
#     "matplotlib",
#     "seaborn",
#     "scikit-learn",
#     "joblib",
#     "cotescore",
# ]
#
# [tool.uv.sources]
# cotescore = { path = "/home/jbantu/cotescore", editable = true }
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import re
    import sys
    from pathlib import Path

    import joblib
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from cotescore.ocr import spacer, text_to_counter

    # The router's features come from scripts/pipeline/features.py rather than
    # being defined here, so that the model fitted below and route.py score
    # identical inputs. Editing that module invalidates any saved router.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "pipeline"))
    from features import FEAT_COLS, feature_frame

    sns.set_theme(style="whitegrid", context="notebook")
    return (
        FEAT_COLS,
        LogisticRegression,
        Path,
        RandomForestClassifier,
        StandardScaler,
        cross_val_predict,
        feature_frame,
        joblib,
        make_pipeline,
        mo,
        np,
        pd,
        plt,
        re,
        sns,
        spacer,
        text_to_counter,
    )


@app.cell
def _(mo):
    mo.md("""
    # Hybrid routing: in-domain (160, CV) and production transfer (160 → 300)

    Greedy-default + selective hot resampling. The router is trained on 160-DPI
    greedy features. Two evaluation regimes share one pipeline:

    - **160, in-domain CV** — 5-fold out-of-fold scores on 160.
    - **300, 160 → 300 transfer** — fit on all 160, applied to the unseen 300 run.

    Every table and plot is derived from one tidy `results` frame.
    """)
    return


@app.cell
def _(Path, feature_frame, np, pd, re, spacer, text_to_counter):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    OUT = PROJECT_ROOT / "output" / "ocr_batches"
    FIG_DIR = PROJECT_ROOT / "data" / "figures"

    DIRS = {
        160: {"t0": "selfconsistency_160_t0",
              "hot": {"0.1": "selfconsistency_160_t0.1", "0.5": "selfconsistency_160_t0.5", "1.0": "selfconsistency_160"}},
        300: {"t0": "selfconsistency_300_t0",
              "hot": {"0.1": "selfconsistency_300_t0.1", "0.5": "selfconsistency_300_t0.5", "1.0": "selfconsistency_300"}},
    }

    def normalize(t):
        return re.sub(r"\s+", " ", str(t).lower()).strip()

    def _hot_series(d):
        c = np.load(OUT / d / "pairwise_cache.npz", allow_pickle=True)
        return pd.Series(c["G"].mean(axis=1), index=list(c["base_order"]))

    def load(dpi):
        """Return (cold greedy SpACER, greedy GT-free X, {temp: hot SpACER}) aligned to one base order."""
        cfg = DIRS[dpi]
        order = list(np.load(OUT / cfg["hot"]["1.0"] / "pairwise_cache.npz", allow_pickle=True)["base_order"])
        hots = {t: _hot_series(d).reindex(order).values for t, d in cfg["hot"].items()}

        d0 = pd.read_csv(PROJECT_ROOT / "data" / cfg["t0"] / "manifest.csv").merge(
            pd.read_csv(OUT / cfg["t0"] / "results.csv"), on="custom_id", how="left"
        )
        d0["ocr_text"] = d0["ocr_text"].fillna("")
        d0 = d0.drop_duplicates("base_custom_id").set_index("base_custom_id").reindex(order)
        cold = np.array([
            spacer(text_to_counter(normalize(d0.loc[b, "gt_text"])),
                   text_to_counter(normalize(d0.loc[b, "ocr_text"]))) for b in order
        ])
        # A DataFrame, not an array, so fitting populates feature_names_in_ and
        # route.py can assert the columns match rather than trust their order.
        X = feature_frame(d0.loc[b, "ocr_text"] for b in order)
        return cold, X, hots

    cold160, X160, hots160 = load(160)
    cold300, X300, hots300 = load(300)
    return FIG_DIR, OUT, X160, X300, cold160, cold300, hots160, hots300


@app.cell
def _(mo):
    label_thr = mo.ui.slider(start=0.1, stop=1.0, step=0.05, value=0.2,
                             label="catastrophe label (160 greedy SpACER >)")
    label_thr
    return (label_thr,)


@app.cell
def _(
    LogisticRegression,
    RandomForestClassifier,
    StandardScaler,
    X160,
    X300,
    cold160,
    cross_val_predict,
    label_thr,
    make_pipeline,
):
    def make_lr():
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))

    def make_rf():
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0)

    # Router is always trained on 160; scored in-domain (CV) for 160 and by
    # direct transfer for 300. Keyed (eval_dpi, router) -> per-crop P(catastrophe).
    y160 = (cold160 > label_thr.value).astype(int)
    prob = {
        (160, "logreg"): cross_val_predict(make_lr(), X160, y160, cv=5, method="predict_proba")[:, 1],
        (160, "random forest"): cross_val_predict(make_rf(), X160, y160, cv=5, method="predict_proba")[:, 1],
        (300, "logreg"): make_lr().fit(X160, y160).predict_proba(X300)[:, 1],
        (300, "random forest"): make_rf().fit(X160, y160).predict_proba(X300)[:, 1],
    }
    n_pos = int(y160.sum())
    return make_rf, n_pos, prob, y160


@app.cell
def _(mo):
    mo.md("""
    ## Export the router

    Fits the forest on all of 160 -- the same estimator and the same
    `(X160, y160)` as the `(300, "random forest")` transfer scored above --
    and writes it to `data/production/router_rf.joblib` for `route.py`.

    The label threshold is a slider, so it is saved alongside the model:
    without it the artifact cannot be reproduced, and the operating point
    is a number the paper has to report.
    """)
    return


@app.cell
def _(FEAT_COLS, Path, X160, joblib, label_thr, make_rf, mo, n_pos, y160):
    _out = Path(__file__).resolve().parent.parent / "data" / "production" / "router_rf.joblib"
    _out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": make_rf().fit(X160, y160),
            "features": FEAT_COLS,
            "label_threshold": label_thr.value,
            "n_positive": n_pos,
            "n_train": len(y160),
            "trained_on": "160-DPI greedy olmOCR output; label = SpACER > label_threshold",
        },
        _out,
    )
    mo.md(
        f"Saved router to `{_out.relative_to(Path(__file__).resolve().parent.parent)}` "
        f"— trained on {len(y160)} crops, {n_pos} positive "
        f"at SpACER > {label_thr.value:.2f}."
    )
    return


@app.cell
def _(cold160, cold300, hots160, hots300, np, pd, prob):
    def _sweep(cold, hot, score):
        order = np.argsort(score)[::-1]
        n = len(score)
        out = []
        for k in range(n + 1):
            err = cold.copy()
            err[order[:k]] = hot[order[:k]]
            out.append((k / n, err.mean(), np.median(err)))
        return out

    # One tidy frame: full resample sweep for every setting x router x temp.
    # Reference points live inside it -- all-cold = rate 0, all-hot = rate 1,
    # oracle = the "pick better per crop" router.
    _settings = [
        (160, "in-domain CV", cold160, hots160),
        (300, "160 -> 300 transfer", cold300, hots300),
    ]
    _rows = []
    for _dpi, _regime, _cold, _hots in _settings:
        for _router in ["logreg", "random forest", "oracle"]:
            for _temp, _hot in _hots.items():
                _score = (_cold - _hot) if _router == "oracle" else prob[(_dpi, _router)]
                for _rate, _mean, _med in _sweep(_cold, _hot, _score):
                    _rows.append({
                        "eval_dpi": _dpi,
                        "regime": _regime,
                        "router": _router,
                        "resample_temp": _temp,
                        "resample_rate": _rate,
                        "mean_spacer": _mean,
                        "median_spacer": _med,
                    })
    results = pd.DataFrame(_rows)
    return (results,)


@app.cell
def _(mo, results):
    mo.md(f"""
    `results`: {len(results)} rows. Derive tables below by filtering; export with `.to_latex()`.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Error concentration, 160 vs 300 (greedy baseline)

    Rank crops by greedy SpACER (worst first) and ask what share of the
    *total* error the top X% of crops account for, swept over X. A dashed
    line marks the top-20% reference point. This is the Pareto structure that
    makes targeted resampling worthwhile in the first place.
    """)
    return


@app.cell
def _(cold160, cold300, np, plt, sns):
    def concentration_curve(cold):
        srt = np.sort(cold)[::-1]
        cum = 100 * np.cumsum(srt) / srt.sum()
        pct_crops = 100 * np.arange(1, len(srt) + 1) / len(srt)
        return pct_crops, cum

    _color = sns.color_palette("Dark2", n_colors=1)[0]
    fig_conc, axes_conc = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for _ax, _dpi, _cold in zip(axes_conc, [160, 300], [cold160, cold300]):
        _x, _y = concentration_curve(_cold)
        sns.lineplot(x=_x, y=_y, color=_color, ax=_ax)
        _ax.axvline(20, color="0.5", linestyle="--", linewidth=1)
        _ax.set_title(f"{_dpi} DPI")
        _ax.set_xlabel("top % of crops (by greedy SpACER)")
        _ax.set_ylim(0, 100)
    axes_conc[0].set_ylabel("cumulative % of total error")
    fig_conc.suptitle("Error concentration, greedy baseline")
    fig_conc.tight_layout()
    fig_conc
    return


@app.cell
def _(mo):
    mo.md("""
    ## Reference points (hot = temp 1.0)
    """)
    return


@app.cell
def _(pd, results):
    def reference(df):
        out = []
        for (dpi, regime), g in df[df.resample_temp == "1.0"].groupby(["eval_dpi", "regime"], sort=False):
            orc = g[g.router == "oracle"].sort_values("resample_rate")
            cold_row = orc.iloc[0]
            hot_row = orc.iloc[-1]
            best = orc.loc[orc.mean_spacer.idxmin()]
            out += [
                {"eval_dpi": dpi, "regime": regime, "strategy": "cold",
                 "mean": cold_row.mean_spacer, "median": cold_row.median_spacer, "resample_rate": 0.0},
                # all-hot is a single hot pass (no router, no second decode), so
                # its cost is one pass -> resample_rate 0, a different baseline
                # temperature rather than a point on the resample axis.
                {"eval_dpi": dpi, "regime": regime, "strategy": "hot",
                 "mean": hot_row.mean_spacer, "median": hot_row.median_spacer, "resample_rate": 0.0},
                {"eval_dpi": dpi, "regime": regime, "strategy": "oracle",
                 "mean": best.mean_spacer, "median": best.median_spacer, "resample_rate": best.resample_rate},
            ]
        return pd.DataFrame(out)

    ref_table = reference(results).round(4)
    ref_table
    return


@app.cell
def _(mo):
    mo.md("""
    ## Operating points (nearest to target resample budget)
    """)
    return


@app.cell
def _(pd, results):
    def points_at(df, targets=(0.05, 0.10, 0.15), temp="1.0", routers=("logreg", "random forest")):
        sub = df[(df.resample_temp == temp) & (df.router.isin(routers))]
        keep = []
        for (dpi, regime, router), g in sub.groupby(["eval_dpi", "regime", "router"], sort=False):
            for tr in targets:
                r = g.iloc[(g.resample_rate - tr).abs().argmin()]
                keep.append({
                    "eval_dpi": dpi, "regime": regime, "router": router,
                    "target_rate": tr, "resample_rate": round(r.resample_rate, 4),
                    "mean": round(r.mean_spacer, 4), "median": round(r.median_spacer, 4),
                })
        return pd.DataFrame(keep)

    op_table = points_at(results)
    op_table
    return


@app.cell
def _():
    # error reduction from cold to hybrid on 160
    print(1- 0.0424/0.1301)
    # error reduction from cold to hybrid on 300
    print(1- 0.0308/0.0510)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Routing performance, 160 vs 300 (hot = temp 1.0)

    Rows = {mean, median}; columns = {160, 300}; lines = router.
    """)
    return


@app.cell
def _(results):
    def facet_long(df):
        """Melt the wide sweep into stat-long form for seaborn faceting."""
        d = df.melt(
            id_vars=["eval_dpi", "regime", "router", "resample_temp", "resample_rate"],
            value_vars=["mean_spacer", "median_spacer"],
            var_name="stat", value_name="spacer",
        )
        d["stat"] = d["stat"].map({"mean_spacer": "mean", "median_spacer": "median"})
        d["resample_pct"] = 100 * d["resample_rate"]
        d["DPI"] = d["eval_dpi"].astype(str) + " DPI"
        return d

    results_long = facet_long(results)
    return (results_long,)


@app.cell
def _(FIG_DIR, n_pos, results_long, sns):
    # Router identity is qualitative (no order) -> ColorBrewer Dark2. Oracle keeps
    # a dashed linestyle too, so identity never rests on colour alone.
    _dark2 = sns.color_palette("Dark2", n_colors=3).as_hex()
    _pal = {"oracle": _dark2[0], "logreg": _dark2[1], "random forest": _dark2[2]}
    _dashes = {"oracle": (4, 2), "logreg": "", "random forest": ""}
    _order = ["oracle", "logreg", "random forest"]

    g1 = sns.relplot(
        data=results_long[results_long.resample_temp == "1.0"],
        x="resample_pct", y="spacer", hue="router", style="router",
        palette=_pal, dashes=_dashes, hue_order=_order, style_order=_order,
        row="stat", col="DPI", row_order=["mean", "median"], col_order=["160 DPI", "300 DPI"],
        kind="line", linewidth=2, errorbar=None,
        height=3.2, aspect=1.35,
        facet_kws=dict(sharex=True, sharey=False, margin_titles=True),
    )
    g1.set_axis_labels("resample rate (%)", "SpACER")
    g1.set_titles(col_template="{col_name}", row_template="{row_name}")
    g1.set(xlim=(0, 40))
    g1.legend.set_title("router")
    g1.figure.suptitle(f"Per-crop Routing performance, hot = temp 1.0 (n catastrophe 160={n_pos})", y=1.02)
    g1.figure.savefig(FIG_DIR / "routing_performance.pdf", bbox_inches="tight")
    g1.figure.savefig(FIG_DIR / "routing_performance.png", dpi=200, bbox_inches="tight")
    g1.figure
    return


@app.cell
def _(mo):
    mo.md("""
    ## Resample temperature, 160 vs 300 (random forest router)

    Rows = {mean, median}; columns = {160, 300}; lines = resample temperature.
    """)
    return


@app.cell
def _(FIG_DIR, results_long, sns):
    # ColorBrewer RdYlBu (diverging), reversed so cold->blue, hot->red. Sampled
    # from the full 11-class Brewer set and picking indices that skip the pale
    # near-white band at the diverging midpoint, so all 4 stay visible on white.
    # Matches selfconsistency_temperature_sweep's palette (which also has temp
    # 2.0), so shared labels get identical colours across notebooks.
    _order = ["0.1", "0.5", "1.0"]
    _full = sns.color_palette("RdYlBu_r", n_colors=11)
    _pal = dict(zip(["0.1", "0.5", "1.0", "2.0"], [_full[i] for i in [0, 2, 8, 10]]))

    g2 = sns.relplot(
        data=results_long[results_long.router == "random forest"],
        x="resample_pct", y="spacer", hue="resample_temp",
        palette=_pal, hue_order=_order,
        row="stat", col="DPI", row_order=["mean", "median"], col_order=["160 DPI", "300 DPI"],
        kind="line", linewidth=2, errorbar=None,
        height=3.2, aspect=1.35,
        facet_kws=dict(sharex=True, sharey=False, margin_titles=True),
    )
    g2.set_axis_labels("resample rate (%)", "SpACER")
    g2.set_titles(col_template="{col_name}", row_template="{row_name}")
    g2.set(xlim=(0, 40))
    g2.legend.set_title("resample temp")
    g2.figure.suptitle("Resample temperature, random forest router", y=1.02)
    g2.figure.savefig(FIG_DIR / "resample_temperature.pdf", bbox_inches="tight")
    g2.figure.savefig(FIG_DIR / "resample_temperature.png", dpi=200, bbox_inches="tight")
    g2.figure
    return


@app.cell
def _(mo):
    mo.md("""
    ## What is the random forest keying on?

    Gini importance of each GT-free feature, from a random forest refit on all
    160-DPI crops (the router's training domain) with the same hyperparameters
    as the routed model.
    """)
    return


@app.cell
def _(FEAT_COLS, RandomForestClassifier, X160, mo, y160):
    _labels = {
        "clen": "output length (chars)",
        "cwords": "word count",
        "crep": "trigram repetition rate",
        "ccomp": "gzip compression ratio",
    }
    _rf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=0
    ).fit(X160, y160)
    _imp = sorted(
        zip(FEAT_COLS, _rf.feature_importances_), key=lambda kv: kv[1], reverse=True
    )
    _rows = [f"| {_labels.get(f, f)} | `{f}` | {v:.3f} |" for f, v in _imp]
    mo.md(
        "| feature | col | importance |\n|---|---|---|\n" + "\n".join(_rows)
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Is Cyrillic/CJK hallucination present at the router's operating point?

    The router only ever sees greedy (temp-0) text. Cyrillic/CJK prevalence by
    decoding temperature, at both DPIs — checking whether this GT-free signal is
    even available at the greedy operating point, or only shows up once sampling
    gets hot.
    """)
    return


@app.cell
def _(OUT, mo, pd):
    def _nlc(t):
        # Cyrillic (U+0400-04FF) or CJK unified ideographs (U+4E00-9FFF) --
        # scripts with no legitimate presence in this English Victorian corpus.
        t = str(t)
        return sum(1 for ch in t if ("Ѐ" <= ch <= "ӿ") or ("一" <= ch <= "鿿"))

    _runs = [
        (160, "0 (greedy)", "selfconsistency_160_t0"), (160, "0.1", "selfconsistency_160_t0.1"),
        (160, "0.5", "selfconsistency_160_t0.5"), (160, "1.0 (hot)", "selfconsistency_160"),
        (160, "2.0", "selfconsistency_160_t2.0"),
        (300, "0 (greedy)", "selfconsistency_300_t0"), (300, "0.1", "selfconsistency_300_t0.1"),
        (300, "0.5", "selfconsistency_300_t0.5"), (300, "1.0 (hot)", "selfconsistency_300"),
        (300, "2.0", "selfconsistency_300_t2.0"),
    ]
    _rows = []
    for _dpi, _lab, _d in _runs:
        _f = OUT / _d / "results.csv"
        if not _f.exists():
            continue
        _df = pd.read_csv(_f)
        _df["ocr_text"] = _df["ocr_text"].fillna("")
        _cnt = _df["ocr_text"].map(_nlc)
        _rows.append(f"| {_dpi} | {_lab} | {len(_df):,} | {int((_cnt > 0).sum()):,} ({100 * (_cnt > 0).mean():.1f}%) |")

    mo.md(
        "| DPI | temperature | samples | samples with Cyrillic/CJK |\n|---|---|---|---|\n"
        + "\n".join(_rows)
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    - **Errors are pareto distributed.** This supports previous work and means that targeted resampling can significantly reduce mean error.
    - **Simple random forest can act as a discriminator** The model works well enough to reduce mean error on 160DPI images by 69%.
    - **The gap to the oracle is the detector's headroom** — the oracle frontier
      (dashed) is the best any router could do at each budget.
    - **Production approach:** run greedy once,
      score each output with the GT-free classifier, and pay for a second
      hot pass only on the flagged minority. No ground truth required at
      inference.
    """)
    return


if __name__ == "__main__":
    app.run()
