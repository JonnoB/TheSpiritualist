# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "numpy",
#     "matplotlib",
#     "seaborn",
#     "scikit-learn",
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
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from cotescore.ocr import spacer, text_to_counter

    sns.set_theme(style="whitegrid", context="notebook")
    return Path, mo, np, pd, plt, re, sns, spacer, text_to_counter


@app.cell
def _(mo):
    mo.md("""
    # Temperature sweep: which temperature, and how few samples?

    Self-consistency instability computed at four sampling temperatures
    (0.1, 0.5, 1.0, 2.0), each a full 425-crop × 30-sample run at 160 DPI.
    For every temperature we ask the same two things:

    1. **How well does instability track true quality** (Spearman vs
       true_spacer), and
    2. **how fast does that recover as the number of samples k grows** — since
       you can't run 30x on a real corpus.

    Spearman is used throughout (threshold-free, unlike AP/ROC-AUC) since this
    line isn't developed further -- the simplest fair comparison is enough.
    """)
    return


@app.cell
def _(Path, pd, re, sns):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    FIG_DIR = PROJECT_ROOT / "data" / "figures"

    # temperature -> batch output dir (1.0 is the original run)
    TEMPS = {
        "0.1": "selfconsistency_160_t0.1",
        "0.5": "selfconsistency_160_t0.5",
        "1.0": "selfconsistency_160",
        "2.0": "selfconsistency_160_t2.0",
    }
    # ColorBrewer RdYlBu (diverging), reversed so cold->blue, hot->red. Sampled
    # from the full 11-class Brewer set and picking indices that skip the pale
    # near-white band at the diverging midpoint, so all 4 stay visible on white.
    _full_rdylbu = sns.color_palette("RdYlBu_r", n_colors=11)
    TEMP_COLORS = dict(zip(TEMPS, [_full_rdylbu[i] for i in [0, 2, 8, 10]]))

    manifest = pd.read_csv(PROJECT_ROOT / "data" / "selfconsistency_160" / "manifest.csv")

    def normalize(t):
        return re.sub(r"\s+", " ", str(t).lower()).strip()

    return FIG_DIR, PROJECT_ROOT, TEMPS, TEMP_COLORS, manifest, normalize


@app.cell
def _(mo):
    recompute = mo.ui.checkbox(value=False, label="force recompute pairwise caches")
    recompute
    return (recompute,)


@app.cell
def _(
    PROJECT_ROOT,
    TEMPS,
    manifest,
    normalize,
    np,
    pd,
    recompute,
    spacer,
    text_to_counter,
):
    N_SAMPLES = 30

    def load_or_build(bdir):
        cache = PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops" / bdir / "pairwise_cache_cotescore.npz"
        if cache.exists() and not recompute.value:
            c = np.load(cache, allow_pickle=True)
            return c["P"], c["G"], list(c["base_order"])
        res = pd.read_csv(PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops" / bdir / "results.csv")
        df = manifest.merge(res, on="custom_id", how="left")
        df["ocr_text"] = df["ocr_text"].fillna("")
        df["on"] = df["ocr_text"].map(normalize)
        df["gn"] = df["gt_text"].map(normalize)
        base = list(dict.fromkeys(df["base_custom_id"]))
        P = np.zeros((len(base), N_SAMPLES, N_SAMPLES))
        G = np.zeros((len(base), N_SAMPLES))
        for ci, b in enumerate(base):
            g = df[df["base_custom_id"] == b].sort_values("sample")
            cs = [text_to_counter(t) for t in g["on"].tolist()[:N_SAMPLES]]
            gc = text_to_counter(g["gn"].iloc[0])
            for a in range(len(cs)):
                G[ci, a] = spacer(gc, cs[a])
                for bb in range(a + 1, len(cs)):
                    P[ci, a, bb] = spacer(cs[a], cs[bb])
                    P[ci, bb, a] = spacer(cs[bb], cs[a])
        np.savez(cache, P=P, G=G, base_order=np.array(base, dtype=object))
        return P, G, base

    data = {t: load_or_build(bdir) for t, bdir in TEMPS.items()}
    return N_SAMPLES, data


@app.cell
def _(
    PROJECT_ROOT,
    TEMPS,
    data,
    mo,
    normalize,
    np,
    pd,
    spacer,
    text_to_counter,
):
    def summarize(tsp, inst):
        row = {
            "true_mean": round(float(tsp.mean()), 3),
            "true_median": round(float(np.median(tsp)), 4),
            "true_max": round(float(tsp.max()), 1),
            "n_catastrophic(>0.5)": int((tsp > 0.5).sum()),
        }
        if inst is None:  # temp 0 is deterministic -> no self-consistency signal
            row.update(full_spearman=None, inst_mean=None, inst_median=None)
        else:
            row.update(
                full_spearman=round(pd.Series(inst).rank().corr(pd.Series(tsp).rank()), 3),
                inst_mean=round(float(inst.mean()), 3),
                inst_median=round(float(np.median(inst)), 4),
            )
        return row

    summ = []
    # temp 0 = true greedy (deterministic, 1 sample/crop): the cold endpoint of
    # the spread. No instability / no detection curve, but its quality anchors
    # the mean/median trade-off. Computed straight from its single outputs.
    t0_res = PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops" / "selfconsistency_160_t0" / "results.csv"
    if t0_res.exists():
        d0 = pd.read_csv(PROJECT_ROOT / "data" / "selfconsistency_160_t0" / "manifest.csv").merge(
            pd.read_csv(t0_res), on="custom_id"
        )
        d0["ocr_text"] = d0["ocr_text"].fillna("")
        tsp0 = np.array([
            spacer(text_to_counter(normalize(g)), text_to_counter(normalize(o)))
            for g, o in zip(d0["gt_text"], d0["ocr_text"])
        ])
        summ.append({"temperature": "0 (greedy)", **summarize(tsp0, None)})

    for ts in TEMPS:
        P, G, _ = data[ts]
        inst = P.sum(axis=(1, 2)) / (P.shape[1] * (P.shape[1] - 1))
        summ.append({"temperature": ts, **summarize(G.mean(axis=1), inst)})

    cols = ["temperature", "full_spearman", "true_mean", "true_median",
            "true_max", "n_catastrophic(>0.5)", "inst_mean", "inst_median"]
    mo.vstack([
        mo.md(
            "**Quality/instability summary across the full temperature spread** "
            "(temp 0 = true greedy; 0.1–2.0 = 30-sample runs). Read `true_mean` "
            "and `true_median` *together*: by **median**, typical OCR quality is "
            "**monotonically best at the coldest setting** (0.018 at greedy → "
            "0.030 at 1.0) — the intuitive result. The **mean** inverts it "
            "entirely, because colder decoding produces a heavier **tail** of "
            "catastrophic repetition loops (`true_max` 9.0 at greedy vs 0.6 at "
            "1.0). So temperature trades **typical quality** against **worst-case "
            "robustness**. Temp 0 has no `full_spearman`/`inst_*` — it's "
            "deterministic, so there's no self-consistency signal to measure "
            "(hence it's absent from the detection panels below). 2.0 is "
            "degenerate on every axis."
        ),
        mo.ui.table(pd.DataFrame(summ)[cols], selection=None),
    ])
    return (summ,)


@app.cell
def _(mo, pd, summ):
    _tex = (
        pd.DataFrame(summ)[["temperature", "true_mean", "true_median"]]
        .rename(columns={"temperature": "Temperature", "true_mean": "Mean SpACER", "true_median": "Median SpACER"})
        .to_latex(
            index=False,
            float_format="%.3f",
            column_format="lcc",
            caption="Mean and median SpACER by sampling temperature (160 DPI, $n=425$ crops).",
            label="tab:temperature_spacer",
        )
    )
    mo.md(f"```latex\n{_tex}\n```")
    return


@app.cell
def _(mo):
    mo.md("""
    ## Error concentration by temperature

    For each temperature, rank crops by mean SpACER across its 30 samples
    (worst first) and ask what share of the *total* error the top X% of
    crops account for, swept over X. A dashed line marks the top-20%
    reference point -- the same concentration view as the DPI sweep, here
    faceted by temperature instead of resolution.
    """)
    return


@app.cell
def _(TEMPS, TEMP_COLORS, data, np, plt, sns):
    def concentration_curve(cold):
        srt = np.sort(cold)[::-1]
        cum = 100 * np.cumsum(srt) / srt.sum()
        pct_crops = 100 * np.arange(1, len(srt) + 1) / len(srt)
        return pct_crops, cum

    fig_conc, axes_conc = plt.subplots(1, len(TEMPS), figsize=(4 * len(TEMPS), 4.2), sharey=True)
    for _ax, _tf in zip(axes_conc, TEMPS):
        _, _G, _ = data[_tf]
        _x, _y = concentration_curve(_G.mean(axis=1))
        sns.lineplot(x=_x, y=_y, color=TEMP_COLORS[_tf], ax=_ax)
        _ax.axvline(20, color="0.5", linestyle="--", linewidth=1)
        _ax.set_title(f"temp {_tf}")
        _ax.set_xlabel("top % of crops")
        _ax.set_ylim(0, 100)
    axes_conc[0].set_ylabel("cumulative % of total error")
    fig_conc.suptitle("Error concentration by temperature (160 DPI)")
    fig_conc.tight_layout()
    fig_conc
    return


@app.cell
def _(TEMPS, data, mo, np, pd):
    def top_frac_share(cold, frac=0.20):
        srt = np.sort(cold)[::-1]
        k = max(1, round(len(srt) * frac))
        return k, 100 * srt[:k].sum() / srt.sum()

    _rows = []
    for _tf in TEMPS:
        _, _G, _ = data[_tf]
        _k, _share = top_frac_share(_G.mean(axis=1))
        _rows.append({"temperature": _tf, "n_crops (top 20%)": _k, "share_of_total_error_%": round(_share, 1)})

    mo.vstack([
        mo.md(
            "**Exact top-20% share** -- the value each panel's dashed line marks "
            "above. For each temperature: sort crops by mean SpACER descending, "
            "take the worst round(20% x 425) = 85 crops, sum their SpACER, and "
            "divide by the SpACER summed across all 425 crops."
        ),
        mo.ui.table(pd.DataFrame(_rows), selection=None),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Detection quality vs repetitions

    Spearman correlation between self-consistency instability and true
    SpACER, bootstrapped over k = number of samples used. Spearman is
    threshold-free (no "bad crop" cutoff needed), so it's the one fair
    cross-temperature comparison -- unlike AP/ROC-AUC, whose "bad" base rate
    differs wildly by temperature (at 2.0 almost every crop is degenerate).
    A temperature whose curve both **sits high** and **rises fast** at low k
    is the operating sweet spot.
    """)
    return


@app.cell
def _(N_SAMPLES, TEMPS, data, np, pd):
    KS = [2, 3, 5, 8, 12, 16, 20, 25, 30]
    N_BOOT = 40
    rng = np.random.default_rng(0)

    def spearman_curve_raw(P, G, temp):
        """Return long-form records: one row per (k, bootstrap rep)."""
        tsp = G.mean(axis=1)
        records = []
        for k in KS:
            for b in range(N_BOOT):
                idx = rng.choice(N_SAMPLES, k, replace=False)
                sub = P[:, idx][:, :, idx]
                inst = sub.sum(axis=(1, 2)) / (k * (k - 1))
                rho = pd.Series(inst).rank().corr(pd.Series(tsp).rank())
                records.append({"temp": temp, "k": k, "boot": b, "spearman": rho})
        return records

    # build the long-form dataframe across all temps
    all_records = []
    for t in TEMPS:
        _P, _G = data[t][:2]
        all_records.extend(spearman_curve_raw(_P, _G, t))

    df_long = pd.DataFrame(all_records)

    # summary dataframe (mean/std per temp x k) — handy for inspection
    spearman_df = (
        df_long.groupby(["temp", "k"])["spearman"]
        .agg(mean="mean", std="std")
        .reset_index()
    )

    spearman_df 
    return (df_long,)


@app.cell
def _(FIG_DIR, TEMP_COLORS, df_long, plt, sns):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.lineplot(
        data=df_long, x="k", y="spearman", hue="temp",
        palette=TEMP_COLORS, marker="o", errorbar="sd", ax=ax
    )
    ax.set_xlabel("number of repeated predictions (k)")
    ax.set_ylabel("Spearman vs true_spacer")
    ax.set_ylim(0, 1.02)
    ax.legend(title="temp", fontsize=8)
    fig.suptitle("Relationship between OCR quality and \n repeated prediction instability")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "temperature_sweep_detection.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "temperature_sweep_detection.png", dpi=200, bbox_inches="tight")
    fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Takeaways

    - **Temperature 1.0 is the operating point**, with 0.5 essentially tied
      (and marginally ahead at k=2–3). Both sit high on Spearman and climb
      steadily as k grows.
    - **Colder is not better.** Temperature 0.1 is the *worst* usable setting —
      low and flat — because near-greedy decoding makes the model
      *confidently* wrong on hard crops (identical wrong samples → low
      instability → the error is invisible to self-consistency). Its OCR is
      also worse on average (higher mean true_spacer).
    - **Temperature 2.0 collapses** — output is degenerate multilingual noise,
      so every crop looks maximally unstable and separation vanishes
      (Spearman ≈ 0). It's the "too hot" end of the inverted-U.
    - **On sample count:** the intuition that a colder temperature would let
      you detect with fewer samples does **not** hold. At the good
      temperatures the Spearman curve keeps rising to k≈20–30; ~10 samples
      already captures most of it, and there's no colder shortcut.
    - **Temperature is a typical-vs-tail trade-off (mean/median split).** The
      trade-off is monotonic once true greedy (temp 0) anchors the cold end: by
      *median*, OCR quality is best at the *coldest* setting (0.018 at greedy,
      rising to 0.030 at 1.0); by *mean* it's worst there (0.130 vs 0.058),
      because colder decoding produces far more catastrophic blowups (`true_max`
      9.0 at greedy vs 0.6 at 1.0 — repetition loops on hard crops). This is why
      both statistics must be reported for a CER-like metric — and it dovetails
      with detection: those cold catastrophes are *stable* (same loop every
      sample), so self-consistency can't see them, which is exactly why the
      coldest usable run scores worst on the Spearman panel.

    So the sweep both picks the temperature (≈0.5–1.0) and settles the
    fewer-samples question (no free lunch from low temperature) — a cleaner,
    more defensible story than asserting 1.0 by default.
    """)
    return


if __name__ == "__main__":
    app.run()
