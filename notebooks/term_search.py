# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "pyarrow",
#     "plotnine",
#     "tqdm",
#     "wordfreq",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import json
    import re
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotnine as p9
    from wordfreq import word_frequency, zipf_frequency

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
    from build_results import load_results
    from normalise import NORMALISATION, normalise

    BATCH_ROOT = PROJECT_ROOT / "output" / "ocr_batches"
    ANALYSIS_DIR = PROJECT_ROOT / "data" / "analysis"
    CACHE = ANALYSIS_DIR / "insertions_by_run"  # one parquet per run, rebuilt only when it changes
    CACHE.mkdir(parents=True, exist_ok=True)
    FIG_DIR = PROJECT_ROOT / "data" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Words are runs of Latin letters in the normalised text, so punctuation,
    # digits and foreign scripts (CJK, Cyrillic, ...) never form a word.
    WORD_RE = re.compile(r"[a-zß-öø-ÿ]+")
    # A word wordfreq knows at all counts as real. It is generous: common OCR
    # junk such as "tbe" (2.6) and "aud" (3.2) is in its web-text lists too.
    REAL_ZIPF = 0.0
    # Terms looked up in the inserted words, matched against whole words. All
    # are absent from the ground truth (checked below), so every hit is an
    # insertion. Add or edit a term freely: no rescan is needed.
    TERMS = {
        "Ouija": (r"ou(?:ij|ji)as?", "Topical"),  # Ouija, Oujia and plurals
        "Ectoplasm": (r"ectoplasm\w*", "Topical"),  # ectoplasmic, ectoplasms, ...
        "Parapsychology": (r"parapsycholog\w*", "Topical"),
        "Telepathy": (r"telepath\w*", "Topical"),  # coined 1882
        "Television": (r"televisions?", "Off-topic"),
    #    "Computer": (r"computers?", "Off-topic"),
        #"Hologram": (r"holograms?", "Off-topic"),
            "Empathy": (r"empathy", "Off-topic"),
       #     "Disco": (r"discos?", "Off-topic"),  
       #     "Paparazzi": (r"paparazzi?", "Off-topic"),  
       # "Radar": (r"radars?", "Off-topic"),
      #  "Radio": (r"radios?", "Off-topic"),  # ratio, radius
        "telegraphy": (r"telegraphy", "Off-topic-test"),
        "Laser": (r"lasers?", "Off-topic"),  # later, laces, loser
        "Nylon": (r"nylons?", "Off-topic"),
    }
    TERM_RES = {t: re.compile(p) for t, (p, _) in TERMS.items()}
    RUN_RE = re.compile(r"^sc_(?P<preset>[a-z-]+)_(?P<dpi>\d+)_t(?P<temperature>[0-9.]+)$")
    FINISHED = {"downloaded", "failed", "expired", "cancelled"}
    MAX_TEMPERATURE = 1.0  # the T=2 runs are gibberish
    MODELS = {"olmocr": "olmOCR-2", "lightonocr": "LightOnOCR-2", "deepseek-ocr": "DeepSeek-OCR-2"}
    MODEL_COLOURS = dict(zip(MODELS.values(), ["#2a78d6", "#eb6834", "#1baf7a"]))
    MODEL_SHAPES = dict(zip(MODELS.values(), ["o", "s", "D"]))
    return (
        ANALYSIS_DIR,
        BATCH_ROOT,
        CACHE,
        FIG_DIR,
        FINISHED,
        MAX_TEMPERATURE,
        MODELS,
        MODEL_COLOURS,
        MODEL_SHAPES,
        NORMALISATION,
        PROJECT_ROOT,
        REAL_ZIPF,
        RUN_RE,
        TERMS,
        TERM_RES,
        WORD_RE,
        hashlib,
        json,
        load_results,
        mo,
        normalise,
        np,
        p9,
        pd,
        re,
        word_frequency,
        zipf_frequency,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Words inserted into the OCR grid

    A word is **inserted** when a model's transcription of a region contains it
    and the ground truth for the whole corpus never does. Each word counts once
    per sample (it is either inserted or it is not), so a sample that loops on a
    word counts once. Rates are inserted words per region read: the count
    divided by the samples actually returned, which puts greedy (one sample per
    region) and the T > 0 runs (20) on the same scale.

    Words wordfreq knows are counted as **real**, and their Zipf frequency (log10
    occurrences per billion words of modern English: "the" is 7.7, "ouija" 2.7)
    shows how surprising each insertion is. The anachronisms (Ouija, ectoplasm,
    parapsychology) and the controls (topical and off-topic modern words) are
    looked up in the same table.

    The grid is `output/ocr_batches/sc_<model>_<dpi>_t<temp>`, greedy to T = 1;
    the pilot and T = 2 runs are left out. Each run is read once and cached in
    `data/analysis/insertions_by_run/`, rebuilt only when its files, the ground
    truth or the normalisation change. The first build reads every sample
    (about 2.9M) and is slow.
    """)
    return


@app.cell
def _(
    NORMALISATION,
    PROJECT_ROOT,
    TERMS,
    TERM_RES,
    WORD_RE,
    hashlib,
    mo,
    normalise,
    pd,
):
    # Ground truth per region (one manifest per DPI; the text is the same at every DPI).
    gt = pd.concat(
        [pd.read_csv(p) for p in sorted((PROJECT_ROOT / "data" / "sc_grid").glob("manifest_*_k1.csv"))]
    ).drop_duplicates("base_custom_id")[["base_custom_id", "crop_path", "page_id", "ssu_id", "gt_text"]]
    gt_vocab = frozenset(w for _t in gt.gt_text for w in WORD_RE.findall(normalise(_t)))
    # Any change to the vocabulary or the tokenising invalidates every run cache.
    vocab_key = hashlib.sha256(
        "\n".join([NORMALISATION, WORD_RE.pattern, *sorted(gt_vocab)]).encode()
    ).hexdigest()[:12]
    _in_gt = {t: sorted(w for w in gt_vocab if r.fullmatch(w)) for t, r in TERM_RES.items()}
    _clash = {t: ws for t, ws in _in_gt.items() if ws}
    mo.md(
        f"**Ground truth:** {len(gt):,} regions, {len(gt_vocab):,} distinct words. "
        + (
            "Every term in `TERMS` is absent from it."
            if not _clash
            else "**These terms are in the ground truth, so they are never counted as inserted:** "
            + "; ".join(f"{t} ({', '.join(ws)})" for t, ws in _clash.items())
        )
        + f" ({len(TERMS)} terms.)"
    )
    return gt, gt_vocab, vocab_key


@app.cell
def _(mo):
    rescan = mo.ui.run_button(label="Read the runs that are not cached yet")
    rescan
    return (rescan,)


@app.cell
def _(
    BATCH_ROOT,
    CACHE,
    FINISHED,
    MAX_TEMPERATURE,
    RUN_RE,
    WORD_RE,
    gt_vocab,
    hashlib,
    json,
    load_results,
    mo,
    normalise,
    pd,
    rescan,
    vocab_key,
):
    def _cache_path(d):
        """The run's cache file, or None while any of its batches is unfinished."""
        bj = d / "batches.json"
        files = sorted((d / "raw").glob("*_output.jsonl"))
        if not files or not bj.exists() or not all(c["status"] in FINISHED for c in json.loads(bj.read_text())):
            return None
        fp = hashlib.sha256(
            json.dumps([vocab_key, *[(f.name, f.stat().st_size) for f in files]]).encode()
        ).hexdigest()[:12]
        return CACHE / f"{d.name}__{fp}.parquet"

    def _build(d, path):
        """One row per returned sample, with the set of words it inserted."""
        rows = [
            {
                "custom_id": cid,
                "finish_reason": r["finish_reason"],
                "inserted": sorted(set(WORD_RE.findall(normalise(r["ocr_text"]))) - gt_vocab),
            }
            for cid, r in load_results(d / "raw").items()
            if r["error"] is None and r["ocr_text"] is not None
        ]
        for old in CACHE.glob(f"{d.name}__*.parquet"):
            old.unlink()
        df = pd.DataFrame(rows)
        df.to_parquet(path, index=False)
        return df

    _runs = {}
    for _d in sorted(BATCH_ROOT.glob("sc_*")):
        _m = RUN_RE.match(_d.name)
        if _m and float(_m["temperature"]) <= MAX_TEMPERATURE:
            _runs[_d.name] = (_d, _m)
    _paths = {name: _cache_path(d) for name, (d, _) in _runs.items()}
    _unfinished = [n for n, p in _paths.items() if p is None]
    _missing = [n for n, p in _paths.items() if p is not None and not p.exists()]
    if rescan.value and _missing:
        for _name in mo.status.progress_bar(_missing, title="Reading runs", show_eta=True):
            _build(_runs[_name][0], _paths[_name])
        _missing = []
    _parts = []
    for _name, _p in _paths.items():
        if _p is None or not _p.exists():
            continue
        _m = _runs[_name][1]
        _parts.append(
            pd.read_parquet(_p).assign(
                run=_name, preset=_m["preset"], dpi=int(_m["dpi"]), temperature=float(_m["temperature"])
            )
        )
    mo.stop(not _parts, mo.md("No runs cached yet: press the button above."))
    samples = pd.concat(_parts, ignore_index=True)
    samples["base_custom_id"], _, _s = samples.custom_id.str.rpartition("__s").T.values
    samples["sample"] = pd.to_numeric(_s)
    scan_status = mo.md(
        f"**{samples.run.nunique()} runs loaded, {len(samples):,} samples.** "
        + (f"{len(_missing)} finished runs are not cached yet (press the button). " if _missing else "")
        + (f"{len(_unfinished)} runs still have unfinished batches and are skipped." if _unfinished else "")
    )
    scan_status
    return (samples,)


@app.cell
def _(ANALYSIS_DIR, MODELS, REAL_ZIPF, TERM_RES, pd, samples, zipf_frequency):
    # One row per (sample, inserted word), and the denominators: samples returned
    # per run and region, including the samples that inserted nothing.
    insertions = (
        samples[["run", "preset", "dpi", "temperature", "base_custom_id", "sample", "custom_id", "finish_reason", "inserted"]]
        .explode("inserted")
        .dropna(subset="inserted")
        .rename(columns={"inserted": "word"})
        .reset_index(drop=True)
    )
    _words = pd.Series(insertions.word.unique())
    _zipf = dict(zip(_words, [zipf_frequency(w, "en") for w in _words]))
    _term = {w: next((t for t, r in TERM_RES.items() if r.fullmatch(w)), None) for w in _words}
    insertions["zipf"] = insertions.word.map(_zipf)
    insertions["real"] = insertions.zipf > REAL_ZIPF
    insertions["term"] = insertions.word.map(_term)
    insertions["model"] = pd.Categorical(insertions.preset.map(MODELS), list(MODELS.values()))
    reads = samples.groupby(["run", "preset", "dpi", "temperature", "base_custom_id"]).size().rename("samples").reset_index()
    reads["model"] = pd.Categorical(reads.preset.map(MODELS), list(MODELS.values()))
    insertions.drop(columns="model").to_parquet(ANALYSIS_DIR / "insertions.parquet", index=False)
    reads.drop(columns="model").to_parquet(ANALYSIS_DIR / "insertion_reads.parquet", index=False)
    return insertions, reads


@app.cell
def _(insertions, pd, reads):
    def insertion_rates(by):
        """Inserted words (all and real) per region read, grouped by `by`."""
        n = reads.groupby(by, observed=True).samples.sum()
        ins = insertions.groupby(by, observed=True).agg(all_words=("word", "size"), real_words=("real", "sum"))
        out = pd.concat([n, ins], axis=1).fillna(0)
        out["all_per_read"] = out.all_words / out.samples
        out["real_per_read"] = out.real_words / out.samples
        out["real_share"] = out.real_words / out.all_words.where(out.all_words > 0)
        return out

    def term_rates(by):
        """% of region reads containing each term, grouped by `by`."""
        n = reads.groupby(by, observed=True).samples.sum()
        hits = insertions.dropna(subset="term").groupby([*by, "term"], observed=True).custom_id.nunique()
        out = hits.unstack("term").reindex(n.index).fillna(0)
        return out.div(n, axis=0).mul(100)

    rates_by_temp = insertion_rates(["model", "temperature"])
    rates_by_temp
    return insertion_rates, term_rates


@app.cell
def _(mo):
    mo.md(r"""
    ## Insertion rate by model and temperature

    `all_per_read` is the mean number of distinct inserted words per region
    read, `real_per_read` the same for words wordfreq knows, pooled over DPI.
    `real_share` is the fraction of insertions that are real words.
    """)
    return


@app.cell
def _(
    ANALYSIS_DIR,
    FIG_DIR,
    MODEL_COLOURS,
    MODEL_SHAPES,
    insertion_rates,
    p9,
    pd,
):
    rates_grid = insertion_rates(["model", "dpi", "temperature"])
    rates_grid.to_csv(ANALYSIS_DIR / "insertion_rates.csv")
    _parts = []
    for _x, _axis in (("dpi", "DPI"), ("temperature", "Sampling temperature")):
        _r = insertion_rates(["model", _x]).reset_index().rename(columns={_x: "x"})
        _parts.append(
            _r.melt(id_vars=["model", "x"], value_vars=["all_per_read", "real_per_read"], var_name="kind", value_name="rate")
            .assign(axis=_axis)
        )
    _d = pd.concat(_parts, ignore_index=True)
    _d["kind"] = pd.Categorical(_d.kind.map({"all_per_read": "All inserted words", "real_per_read": "Real words"}), ["All inserted words", "Real words"])
    _d["axis"] = pd.Categorical(_d.axis, ["DPI", "Sampling temperature"])
    _ticks = sorted(_d.x.unique())
    insertion_plot = (
        p9.ggplot(_d, p9.aes("x", "rate", colour="model", shape="model"))
        + p9.geom_line()
        + p9.geom_point(size=2.5)
        + p9.facet_grid("kind ~ axis", scales="free")
        + p9.scale_x_continuous(breaks=lambda lims: [t for t in _ticks if lims[0] <= t <= lims[1]])
        + p9.scale_y_continuous(limits=(0, None))
        + p9.scale_colour_manual(values=MODEL_COLOURS)
        + p9.scale_shape_manual(values=MODEL_SHAPES)
        + p9.labs(title = "Impact of DPI and Temperature on the inserted word rate", x="", y="Inserted words per region read", colour="", shape="")
        + p9.theme_bw()
        + p9.theme(figure_size=(10, 6), legend_position="bottom")
    )
    insertion_plot.save(FIG_DIR / "insertion_rates.png", dpi=300, verbose=False)
    insertion_plot.draw()
    return


@app.cell
def _(insertions, pd, reads):
    # How surprising are the real insertions? Zipf of each real inserted word
    # (one per sample), pooled over DPI. Zipf 3 is about one per million words.
    _real = insertions[insertions.real]
    zipf_summary = _real.groupby(["model", "temperature"], observed=True).zipf.describe(percentiles=[0.1, 0.5, 0.9])[
        ["count", "10%", "50%", "90%"]
    ]
    zipf_summary["below_3"] = _real.groupby(["model", "temperature"], observed=True).zipf.apply(lambda z: (z < 3).mean())
    zipf_summary = zipf_summary.reindex(
        pd.MultiIndex.from_frame(reads[["model", "temperature"]].drop_duplicates().sort_values(["model", "temperature"]))
    )
    zipf_summary
    return


@app.cell
def _(MODELS, insertions, mo):
    _temps = sorted(t for t in insertions.temperature.unique() if t > 0)
    top_model = mo.ui.dropdown(["All models", *MODELS.values()], value="All models", label="Model")
    top_temp = mo.ui.dropdown({f"T={t:g}": t for t in _temps}, value=f"T={_temps[-1]:g}", label="Compare greedy with")
    top_real = mo.ui.checkbox(value=True, label="Real words only")
    mo.vstack(
        [
            mo.md(r"""
            ## Most inserted words

            Words ranked by how much more often they are inserted at the chosen
            temperature than at greedy (% of region reads, pooled over DPI).
            `regions` counts the distinct crops with at least one such sample.
            """),
            mo.hstack([top_model, top_temp, top_real], justify="start"),
        ]
    )
    return top_model, top_real, top_temp


@app.cell
def _(insertions, pd, reads, top_model, top_real, top_temp):
    _sel = lambda df: df if top_model.value == "All models" else df[df.model == top_model.value]  # noqa: E731
    _ins, _reads = _sel(insertions), _sel(reads)
    if top_real.value:
        _ins = _ins[_ins.real]
    _cols = {}
    for _label, _t in (("greedy", 0.0), (f"T={top_temp.value:g}", top_temp.value)):
        _n = _reads.loc[_reads.temperature == _t, "samples"].sum()
        _cols[_label] = _ins[_ins.temperature == _t].groupby("word").size().div(_n).mul(100) if _n else pd.Series(dtype=float)
    _t_ins = _ins[_ins.temperature == top_temp.value]
    top_words = (
        pd.DataFrame(_cols)
        .fillna(0)
        .assign(increase=lambda d: d.iloc[:, 1] - d.iloc[:, 0])
        .join(_t_ins.groupby("word").agg(regions=("base_custom_id", "nunique"), samples=("custom_id", "size")))
        .join(insertions.drop_duplicates("word").set_index("word")[["zipf", "term"]])
        .sort_values("increase", ascending=False)
        .head(200)
        .round(2)
    )
    top_words
    return


@app.cell
def _(TERMS, insertions, reads):
    # Per term and model: the rate per region read (samples containing the term
    # over samples returned), pooled over DPI and temperature.
    _hits = insertions.dropna(subset="term").groupby(["term", "model"], observed=True).custom_id.nunique()
    _reads = reads.groupby("model", observed=True).samples.sum()
    term_totals = _hits.unstack("model").reindex(index=list(TERMS), columns=_reads.index).fillna(0).div(_reads, axis=1)
    term_totals.columns = term_totals.columns.astype(str)
    term_totals.insert(0, "group", [g for _, g in TERMS.values()])
    # Reads containing the term across all models, so each rate can be weighed
    # against the number of hits behind it.
    term_totals.insert(1, "hits", _hits.groupby("term").sum().reindex(list(TERMS), fill_value=0).astype(int))
    term_totals
    return (term_totals,)


@app.cell
def _(
    TERMS,
    TERM_RES,
    WORD_RE,
    gt,
    insertions,
    normalise,
    reads,
    term_totals,
    word_frequency,
):
    # How many times more often than modern English would predict? If every GT word
    # a model read (each region's words, once per sample) were drawn independently
    # from wordfreq's English, the term would occur p x words times, p being the
    # summed frequency of its inserted variants (ouija, ouijas, ...). The observed
    # count is reads containing the term, each read at most once, so it is the
    # minimum number of occurrences and the ratio a lower bound.
    _n_words = gt.set_index("base_custom_id").gt_text.map(lambda t: len(WORD_RE.findall(normalise(t))))
    _r = reads.assign(n=reads.base_custom_id.map(_n_words))
    _words = insertions.word.drop_duplicates()
    _p = {
        t: sum(word_frequency(w, "en") for w in _words[_words.str.fullmatch(r.pattern)])
        or word_frequency(t.lower(), "en")
        for t, r in TERM_RES.items()
    }
    _models = list(term_totals.columns[2:])
    term_vs_english = term_totals[["group"]].copy()
    term_vs_english["english_freq"] = [_p[t] for t in TERMS]
    _reads = _r.groupby("model", observed=True).samples.sum()
    _words_read = _r.assign(w=_r.samples * _r.n).groupby("model", observed=True).w.sum()
    for _m in _models:
        term_vs_english[_m] = term_totals[_m] * _reads[_m] / (term_vs_english.english_freq * _words_read[_m])
    term_vs_english.round({_m: 2 for _m in _models})
    return (term_vs_english,)


@app.cell
def _(FIG_DIR, MODELS, mo, term_totals, term_vs_english):
    """The per-term rates and their ratio to the English expectation, as two
    booktabs LaTeX tables for the paper."""
    _models = list(MODELS.values())

    def _table(values, caption, label):
        return "\n".join(
            [
                r"\begin{table}[htbp]",
                r"\centering",
                r"\begin{tabular}{llr" + "r" * len(_models) + "}",
                r"\toprule",
                r"\textbf{Term} & \textbf{Group} & \textbf{Hits} & " + " & ".join(rf"\textbf{{{m}}}" for m in _models) + r" \\",
                r"\midrule",
                *[
                    f"{_t} & {term_totals.at[_t, 'group']} & {term_totals.at[_t, 'hits']} & " + " & ".join(f"{_r[m]:.2g}" for m in _models) + r" \\"
                    for _t, _r in values.iterrows()
                ],
                r"\bottomrule",
                r"\end{tabular}",
                rf"\caption{{{caption}}}",
                rf"\label{{{label}}}",
                r"\end{table}",
            ]
        )

    _common = (
        "Anachronistic and control terms in the OCR outputs of the sampling grid "
        "(DPIs and temperatures up to 1 pooled). None appears in the ground truth. "
        "Hits is the number of region reads, summed over models, containing the term. "
    )
    term_rates_tex = _table(
        term_totals[_models] * 100,
        _common + "Each value is the percentage of region reads (samples) by that model "
        "containing the term at least once.",
        "tab:term_rates",
    )
    term_english_tex = _table(
        term_vs_english[_models],
        _common + "Each value is the number of region reads containing the term divided by "
        "the occurrences expected if every ground-truth word the model read were drawn "
        "independently from modern English (wordfreq): 1 means as often as English text "
        "of the same length. A read counts once however often it contains the term, so "
        "the values are lower bounds.",
        "tab:term_vs_english",
    )
    (FIG_DIR / "term_rates.tex").write_text(term_rates_tex + "\n")
    (FIG_DIR / "term_vs_english.tex").write_text(term_english_tex + "\n")
    mo.md(f"```latex\n{term_rates_tex}\n\n{term_english_tex}\n```")
    return


@app.cell
def _(MODELS, TERMS, pd, term_rates):
    # One row per (term, model, axis, x): % of region reads containing the term,
    # pooled over the other axis. Missing combinations are zero.
    _parts = []
    for _x, _axis in (("dpi", "DPI"), ("temperature", "Sampling temperature")):
        _r = term_rates(["model", _x]).reindex(columns=list(TERMS), fill_value=0)
        _parts.append(
            _r.rename_axis(columns="term").stack().rename("rate").reset_index().rename(columns={_x: "x"}).assign(axis=_axis)
        )
    term_counts = pd.concat(_parts, ignore_index=True)
    term_counts["model"] = pd.Categorical(term_counts.model, list(MODELS.values()))
    term_counts["axis"] = pd.Categorical(term_counts.axis, ["DPI", "Sampling temperature"])
    return (term_counts,)


@app.cell
def _(FIG_DIR, MODEL_COLOURS, MODEL_SHAPES, TERMS, p9, term_counts):
    def plot_term(term):
        """DPI and temperature panels of the rate of reads containing one term."""
        d = term_counts[term_counts.term == term]
        ticks = sorted(d.x.unique())  # tick at every DPI and temperature in the grid
        return (
            p9.ggplot(d, p9.aes("x", "rate", colour="model", shape="model"))
            + p9.geom_line()
            + p9.geom_point(size=2.5)
            # free x so DPI and temperature each get their own axis
            + p9.facet_wrap("~axis", scales="free_x")
            + p9.scale_x_continuous(breaks=lambda lims: [t for t in ticks if lims[0] <= t <= lims[1]])
            + p9.scale_y_continuous(limits=(0, None))
            + p9.scale_colour_manual(values=MODEL_COLOURS)
            + p9.scale_shape_manual(values=MODEL_SHAPES)
            + p9.labs(x="", y=f"% of region reads with {term}", colour="", shape="")
            + p9.theme_bw()
            + p9.theme(figure_size=(10, 4), legend_position="top")
        )

    term_plots = {t: plot_term(t) for t in TERMS}
    for _t, _plot in term_plots.items():
        _plot.save(FIG_DIR / f"{_t.lower()}_counts.png", dpi=300, verbose=False)
    return (term_plots,)


@app.cell
def _(FIG_DIR, MODEL_COLOURS, MODEL_SHAPES, TERMS, insertions, p9, pd, reads):
    # The terms pooled into topical and off-topic groups: % of region reads
    # containing any term of the group, pooled over the other axis.
    _kinds = ["Topical terms", "Off-topic terms"]
    _kind = {t: g.split(",")[0] + " terms" for t, (_, g) in TERMS.items()}
    _hits = (
        insertions.dropna(subset="term")
        .assign(kind=lambda d: d.term.map(_kind))
        .drop_duplicates(["custom_id", "kind"])
    )
    _parts = []
    for _x, _axis in (("dpi", "DPI"), ("temperature", "Sampling temperature")):
        _n = reads.groupby(["model", _x], observed=True).samples.sum()
        _r = (
            _hits.groupby(["model", _x, "kind"], observed=True).size().unstack("kind")
            .reindex(index=_n.index, columns=_kinds).fillna(0).div(_n, axis=0).mul(100)
        )
        _parts.append(_r.stack().rename("rate").reset_index().rename(columns={_x: "x"}).assign(axis=_axis))
    _d = pd.concat(_parts, ignore_index=True)
    _d["kind"] = pd.Categorical(_d.kind, _kinds)
    _d["axis"] = pd.Categorical(_d.axis, ["DPI", "Sampling temperature"])
    _ticks = sorted(_d.x.unique())
    group_plot = (
        p9.ggplot(_d, p9.aes("x", "rate", colour="model", shape="model"))
        + p9.geom_line()
        + p9.geom_point(size=2.5)
        # free x so DPI and temperature each get their own axis; free y per row,
        # so the two panels of one group share a y range
        + p9.facet_grid("kind ~ axis", scales="free")
        + p9.scale_x_continuous(breaks=lambda lims: [t for t in _ticks if lims[0] <= t <= lims[1]])
        + p9.scale_y_continuous(limits=(0, None))
        + p9.scale_colour_manual(values=MODEL_COLOURS)
        + p9.scale_shape_manual(values=MODEL_SHAPES)
        + p9.labs(title = "Impact of DPI and Temperature on the inserted word rate", x="", y="% of region reads with a term", colour="", shape="")
        + p9.theme_bw()
        + p9.theme(figure_size=(10, 6), legend_position="bottom")
    )
    group_plot.save(FIG_DIR / "term_group_rates.png", dpi=300, verbose=False)
    group_plot.draw()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Do anachronisms come from long regions?

    Regions are split at the median ground-truth word count. A region counts once
    per model and term group if any of its reads (any DPI or temperature)
    contains a term of the group, so a region that repeats "Ouija" in many
    samples cannot dominate. With no length effect about half the hit regions
    would be long. The difference is the topical share minus the off-topic
    share; its interval and two-sided p are a page bootstrap (pages drawn with
    replacement, each bringing all its regions).
    """)
    return


@app.cell
def _(MODELS, TERMS, WORD_RE, gt, insertions, mo, normalise, np, pd):
    N_BOOT = 10_000
    _region = lambda s: s.str.replace(r"_dpi\d+$", "", regex=True)  # noqa: E731
    _reg = gt.assign(region=_region(gt.base_custom_id)).drop_duplicates("region").set_index("region")
    _words = _reg.gt_text.map(lambda t: len(WORD_RE.findall(normalise(t))))
    _median = _words.median()
    _long = _words > _median
    _kind = {t: g for t, (_, g) in TERMS.items()}
    _hits = (
        insertions.dropna(subset="term")
        .assign(kind=lambda d: d.term.map(_kind), region=lambda d: _region(d.base_custom_id), model=lambda d: d.model.astype(str))
        .drop_duplicates(["model", "kind", "region"])
    )
    _hits = _hits.assign(long=_hits.region.map(_long), page_id=_hits.region.map(_reg.page_id))
    _pages = np.sort(_reg.page_id.unique())
    _w = np.random.default_rng(0).multinomial(len(_pages), np.full(len(_pages), 1 / len(_pages)), size=N_BOOT)
    _rows = []
    for _m in MODELS.values():
        _share, _boot, _row = {}, {}, {"model": _m}
        for _k in ("Topical", "Off-topic"):
            _g = _hits[(_hits.model == _m) & (_hits.kind == _k)].groupby("page_id").long.agg(["sum", "size"]).reindex(_pages, fill_value=0)
            _share[_k] = _g["sum"].sum() / _g["size"].sum()
            with np.errstate(invalid="ignore"):
                _boot[_k] = (_w @ _g["sum"].to_numpy()) / (_w @ _g["size"].to_numpy())
            _row[f"{_k} regions"] = int(_g["size"].sum())
            _row[f"{_k} % long"] = 100 * _share[_k]
        _diff = _boot["Topical"] - _boot["Off-topic"]
        _diff = _diff[np.isfinite(_diff)]
        _row["difference (pp)"] = 100 * (_share["Topical"] - _share["Off-topic"])
        _row["lo"], _row["hi"] = 100 * np.percentile(_diff, [2.5, 97.5])
        _row["p"] = min(1.0, 2 * min((_diff <= 0).mean(), (_diff >= 0).mean()))
        _rows.append(_row)
    length_test = pd.DataFrame(_rows)
    mo.vstack([
        mo.md(f"**{len(_reg):,} regions** split at the median of {_median:g} GT words; {100 * _long.mean():.1f}% are long."),
        length_test.round(1).assign(p=length_test.p.round(4)),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Does an anachronism predict CER?

    Each sample's region CER (from `data/analysis/grid/outputs.parquet`) is
    joined to whether that sample inserted a topical term, an off-topic term,
    or either (All). The plot shows the % of samples with a term in each CER
    band. In the table, `AUROC` is the chance that a sample with a term has a
    higher CER than one without, pooled over the grid. Hard regions produce
    both high CER and terms, so `within-region pct` ranks the CER of each
    sample with a term among all samples of its region in the same run
    (T > 0 only, since greedy has one sample). The null is the mean mid-rank,
    shown as `null pct`. The interval on the excess is a page bootstrap.
    """)
    return


@app.cell
def _(ANALYSIS_DIR, MAX_TEMPERATURE, MODELS, TERMS, insertions, pd, reads):
    # One row per sample in the cached runs, with its CER and a flag per term group.
    _keys = ["model", "dpi", "temp", "crop_id", "sample"]
    _cer = pd.read_parquet(
        ANALYSIS_DIR / "grid" / "outputs.parquet",
        columns=[*_keys, "page_id", "crop_cer"],
        filters=[("temp", "<=", MAX_TEMPERATURE)],
    )
    _runs = reads[["model", "dpi", "temperature"]].drop_duplicates().rename(columns={"temperature": "temp"})
    _runs["model"] = _runs.model.astype(str)
    cer_hits = _cer.merge(_runs, on=["model", "dpi", "temp"])
    _kind = {t: g for t, (_, g) in TERMS.items()}
    _hits = (
        insertions.dropna(subset="term")
        .assign(kind=lambda d: d.term.map(_kind), model=lambda d: d.model.astype(str))
        .rename(columns={"temperature": "temp", "base_custom_id": "crop_id"})
    )
    for _k in ("Topical", "Off-topic"):
        _flag = _hits.loc[_hits.kind == _k, _keys].drop_duplicates().assign(**{_k: True})
        cer_hits = cer_hits.merge(_flag, on=_keys, how="left")
        cer_hits[_k] = cer_hits[_k].fillna(False).astype(bool)
    cer_hits["All"] = cer_hits.Topical | cer_hits["Off-topic"]
    cer_hits["model"] = pd.Categorical(cer_hits.model, list(MODELS.values()))
    return (cer_hits,)


@app.cell
def _(FIG_DIR, MODEL_COLOURS, MODEL_SHAPES, cer_hits, p9, pd):
    _edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, float("inf")]
    _labels = ["≤0.01", "0.01–0.02", "0.02–0.05", "0.05–0.1", "0.1–0.2", "0.2–0.5", "0.5–1", "1–2", ">2"]
    _d = (
        cer_hits.assign(band=pd.cut(cer_hits.crop_cer, _edges, labels=_labels, include_lowest=True))
        .groupby(["model", "band"], observed=True)[["Topical", "Off-topic", "All"]]
        .mean()
        .mul(100)
        .rename_axis(columns="group")
        .stack()
        .rename("rate")
        .reset_index()
    )
    _d["group"] = pd.Categorical(_d.group, ["Topical", "Off-topic", "All"])
    cer_band_plot = (
        p9.ggplot(_d, p9.aes("band", "rate", colour="model", shape="model", group="model"))
        + p9.geom_line()
        + p9.geom_point(size=2.5)
        + p9.facet_wrap("~group", ncol=3)
        + p9.scale_y_continuous(limits=(0, None))
        + p9.scale_colour_manual(values=MODEL_COLOURS)
        + p9.scale_shape_manual(values=MODEL_SHAPES)
        + p9.labs(x="Region CER of the sample", y="% of samples with a term", colour="", shape="")
        + p9.theme_bw()
        + p9.theme(figure_size=(12, 4), legend_position="top", axis_text_x=p9.element_text(rotation=45, ha="right"))
    )
    cer_band_plot.save(FIG_DIR / "term_rate_by_cer.png", dpi=300, verbose=False)
    cer_band_plot.draw()
    return


@app.cell
def _(MODELS, cer_hits, mo, np, pd):
    N_BOOT_CER = 10_000
    _stratum = ["model", "dpi", "temp", "crop_id"]
    _c = cer_hits.assign(
        pct=cer_hits.groupby(_stratum, observed=True).crop_cer.rank(pct=True),
        n=cer_hits.groupby(_stratum, observed=True).crop_cer.transform("size"),
    )
    # Mid-rank percentile of a random sample among n: (n + 1) / 2n.
    _c["excess"] = _c.pct - (_c.n + 1) / (2 * _c.n)
    _pages = np.sort(_c.page_id.unique())
    _w = np.random.default_rng(0).multinomial(len(_pages), np.full(len(_pages), 1 / len(_pages)), size=N_BOOT_CER)
    _rows = []
    for _m in MODELS.values():
        _cm = _c[_c.model == _m]
        _ranks = _cm.crop_cer.rank().to_numpy()
        for _k in ("Topical", "Off-topic", "All"):
            _hit = _cm[_k].to_numpy()
            _n1, _n0 = _hit.sum(), (~_hit).sum()
            # Within region: only strata with several samples, some without the term.
            _within = _cm[_hit & (_cm.n > 1) & (_cm.groupby(_stratum, observed=True)[_k].transform("sum") < _cm.n)]
            _g = _within.groupby("page_id").excess.agg(["sum", "size"]).reindex(_pages, fill_value=0)
            with np.errstate(invalid="ignore"):
                _boot = (_w @ _g["sum"].to_numpy()) / (_w @ _g["size"].to_numpy())
            _boot = _boot[np.isfinite(_boot)]
            _rows.append(
                {
                    "model": _m,
                    "group": _k,
                    "samples with term": int(_n1),
                    "median CER with": _cm.crop_cer[_hit].median(),
                    "median CER without": _cm.crop_cer[~_hit].median(),
                    "AUROC": (_ranks[_hit].sum() - _n1 * (_n1 + 1) / 2) / (_n1 * _n0) if _n1 else np.nan,
                    "within-region n": len(_within),
                    "within-region pct": _within.pct.mean(),
                    "null pct": (_within.pct - _within.excess).mean(),
                    "excess lo": np.percentile(_boot, 2.5) if len(_boot) else np.nan,
                    "excess hi": np.percentile(_boot, 97.5) if len(_boot) else np.nan,
                }
            )
    cer_term_test = pd.DataFrame(_rows)
    mo.vstack([
        mo.md(f"**{len(cer_hits):,} samples** with a CER, {int(cer_hits.All.sum()):,} of them with a term."),
        cer_term_test.round(3),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Do anachronisms come from unstable regions?

    Each region read at k = 20 (T > 0, draw 0 of `data/analysis/grid/disagreement.parquet`)
    is a cell, scored by its disagreement and by the fraction of its samples
    with a term. Every test runs separately within each model, DPI and
    temperature, so neither drives the comparison. `pct` ranks each cell's
    disagreement among all cells of its condition (0 to 1), and `median pct`
    is the median over the cells with a term, with a null of 0.5. The summary
    gives it pooled over all conditions and counts the conditions where it is
    above 0.5, since a few conditions hold most of the terms. `rho term` is
    the Spearman correlation of disagreement with the fraction of k with a term,
    and `rho new words` with the count of distinct inserted words (words absent
    from the ground truth) across the k samples. The summary counts the
    conditions where each is above its null.
    """)
    return


@app.cell
def _(ANALYSIS_DIR, MAX_TEMPERATURE, MODELS, insertions, mo, np, pd, reads):
    _keys = ["model", "dpi", "temp", "crop_id"]
    _rn = {"temperature": "temp", "base_custom_id": "crop_id"}
    _ins = insertions[insertions.temperature > 0].rename(columns=_rn).assign(model=lambda d: d.model.astype(str))
    _reads = reads[reads.temperature > 0].rename(columns=_rn).assign(model=lambda d: d.model.astype(str))
    dis_cells = (
        pd.read_parquet(
            ANALYSIS_DIR / "grid" / "disagreement.parquet",
            columns=[*_keys, "page_id", "disagreement"],
            filters=[("k", "=", 20), ("draw", "=", 0), ("temp", "<=", MAX_TEMPERATURE)],
        )
        .merge(_reads[[*_keys, "samples"]], on=_keys)
        .join(_ins.dropna(subset="term").groupby(_keys).custom_id.nunique().rename("n_term"), on=_keys)
        .join(_ins.groupby(_keys).word.nunique().rename("n_new"), on=_keys)
        .fillna({"n_term": 0, "n_new": 0})
    )
    dis_cells["frac_term"] = dis_cells.n_term / dis_cells.samples
    dis_cells["pct"] = dis_cells.groupby(["model", "dpi", "temp"]).disagreement.rank(pct=True)
    _rows = []
    for (_m, _dpi, _t), _s in dis_cells.groupby(["model", "dpi", "temp"]):
        _hit = (_s.n_term > 0).to_numpy()
        _n1 = _hit.sum()
        _rows.append(
            {
                "model": _m,
                "dpi": _dpi,
                "temp": _t,
                "cells with term": int(_n1),
                "median dis with": _s.disagreement[_hit].median(),
                "median dis without": _s.disagreement[~_hit].median(),
                "median pct": _s.pct[_hit].median(),
                "rho term": _s.frac_term.corr(_s.disagreement, method="spearman") if _n1 else np.nan,
                "rho new words": _s.n_new.corr(_s.disagreement, method="spearman"),
            }
        )
    dis_term_test = pd.DataFrame(_rows)
    dis_term_test["model"] = pd.Categorical(dis_term_test.model, list(MODELS.values()))
    _hits = dis_cells[dis_cells.n_term > 0]
    _summary = dis_term_test.groupby("model", observed=True).agg(
        conditions=("median pct", "size"),
        with_term=("median pct", "count"),
        cells_with_term=("cells with term", "sum"),
        pct_above_half=("median pct", lambda x: int((x > 0.5).sum())),
        pct_lowest=("median pct", "min"),
        rho_term_median=("rho term", "median"),
        rho_new_positive=("rho new words", lambda x: int((x > 0).sum())),
        rho_new_median=("rho new words", "median"),
    )
    _summary.insert(3, "pooled_median_pct", _hits.groupby("model").pct.median())
    mo.vstack([_summary.round(3), dis_term_test.round(3)])
    return


@app.cell
def _(TERMS, mo):
    term_pick = mo.ui.dropdown(list(TERMS), value=next(iter(TERMS)), label="Term")
    term_pick
    return (term_pick,)


@app.cell
def _(term_pick, term_plots):
    term_plots[term_pick.value].draw()
    return


@app.cell
def _(insertions, term_pick):
    # Per region: in how many samples does the term appear? A real printed word is
    # found in many samples across temperatures; a hallucination in one or two.
    by_region = (
        insertions[insertions.term == term_pick.value]
        .groupby("base_custom_id")
        .agg(
            samples_with_term=("custom_id", "nunique"),
            runs=("run", "nunique"),
            min_temp=("temperature", "min"),
            models=("preset", lambda s: ", ".join(sorted(set(s)))),
        )
        .sort_values(["min_temp", "samples_with_term"], ascending=[True, False])
        .reset_index()
    )
    by_region
    return


@app.cell
def _(insertions, mo, term_pick):
    picker = mo.ui.table(
        insertions.loc[
            insertions.term == term_pick.value,
            ["run", "custom_id", "preset", "dpi", "temperature", "sample", "finish_reason", "word"],
        ].sort_values(["temperature", "custom_id", "preset"]),
        selection="single",
        page_size=15,
        label="Pick a sample to view its crop",
    )
    picker
    return (picker,)


@app.cell
def _(BATCH_ROOT, PROJECT_ROOT, TERMS, gt, json, mo, re):
    def fetch_choice(run, custom_id):
        """The sample's returned choice, read on demand from the run's raw files."""
        needle = f'"custom_id":"{custom_id}"'
        for path in sorted((BATCH_ROOT / run / "raw").glob("*_output.jsonl")):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if needle not in line:
                        continue
                    choices = ((json.loads(line).get("response") or {}).get("body") or {}).get("choices") or []
                    if choices:
                        return choices[0]
        return None

    def show_sample(run, custom_id, term):
        """The sample's crop, its ground truth and the model output with the term marked."""
        choice = fetch_choice(run, custom_id)
        if choice is None:
            return mo.md(f"`{custom_id}` not found in `{run}/raw`.")
        out = choice.get("message", {}).get("content") or ""
        region = gt.set_index("base_custom_id").loc[custom_id.rpartition("__s")[0]]
        marked = re.sub(rf"(?i)\b({TERMS[term][0]})\b", r"**>>\1<<**", out)
        return mo.vstack(
            [
                mo.md(f"### `{custom_id}` in `{run}`  \nfinish_reason: `{choice.get('finish_reason')}`"),
                mo.image(PROJECT_ROOT / region.crop_path),
                mo.hstack(
                    [
                        mo.vstack([mo.md("**Ground truth**"), mo.md(f"```\n{region.gt_text}\n```")]),
                        mo.vstack([mo.md(f"**Model output** ({term} marked)"), mo.md(marked)]),
                    ],
                    widths="equal",
                    align="start",
                ),
            ]
        )

    return (show_sample,)


@app.cell
def _(mo, picker, show_sample, term_pick):
    mo.stop(picker.value.empty, mo.md("Select a row above."))
    _sel = picker.value.iloc[0]
    show_sample(_sel.run, _sel.custom_id, term_pick.value)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Example for the paper

    A sentence invented whole: the page calls Wallace "an avowed Spiritualist", and
    olmOCR-2 gives him a made-up biography instead. Change the run and the id to
    show another sample.
    """)
    return


@app.cell
def _(show_sample):
    show_sample("sc_olmocr_100_t0.8", "0008_p008_ssu_20_col_1_p03_dpi100__s19", "Parapsychology")
    return


if __name__ == "__main__":
    app.run()
