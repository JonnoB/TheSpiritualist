# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "pyarrow",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import html
    import json
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    ROOT = Path(__file__).resolve().parent.parent
    DATA = ROOT / "data" / "production_240"
    PRICE_PER_MILLION = 0.10  # USD, input and output tokens alike

    summary = json.loads((DATA / "run_summary.json").read_text())
    estimates = json.loads((DATA / "cer_estimates.json").read_text())
    dataset = pd.read_parquet(DATA / "final_dataset.parquet")
    page_check = pd.read_parquet(DATA / "page_check.parquet")
    term_hits = pd.read_parquet(DATA / "term_hits.parquet")
    dates = pd.read_csv(ROOT / "data" / "issue_date_mapping.csv", dtype={"folder": str})
    issue_date = dict(zip(dates.folder, dates.standardised_date))
    return (
        PRICE_PER_MILLION,
        ROOT,
        DATA,
        dataset,
        estimates,
        html,
        issue_date,
        mo,
        page_check,
        pd,
        summary,
        term_hits,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # The 240 DPI production dataset

    Greedy olmOCR text, with clean medoid repair for loops. A loop is an output
    that hit the token cap, or whose trigram repetition is above 0.3 once tokens
    with no letter or digit are ignored, so printed dot leaders do not count. A
    looped region takes the medoid of its T = 1 samples that are not loops.

    Built by `scripts/pipeline/build_dataset_240.py` and
    `scripts/pipeline/build_calibration_240.py`.
    """)
    return


@app.cell
def _(estimates, mo, pd):
    _b, _c, _p = estimates["benchmark"], estimates["calibrated"], estimates["page_check"]

    def _pct(x):
        return f"{100 * x:.2f}%"

    def _ci(i):
        return f"{_pct(i[0])} to {_pct(i[1])}"

    cer_table = pd.DataFrame([
        ("Estimated: GT benchmark rate", "CER", _pct(_b["pooled_cer"]), _ci(_b["interval"]), "OCR only"),
        ("Calibrated: disagreement bins, corpus", "CER", _pct(_c["corpus_cer"]), _ci(_c["interval"]), "OCR only, fitted on GT crops"),
        ("Calibrated: text regions only", "CER", _pct(_c["text_regions_cer"]), _ci(_c["text_regions_interval"]), "OCR only, fitted on GT crops"),
        ("Page check: 49 GT pages", "SpACER", _pct(_p["measured_spacer"]), _ci(_p["measured_spacer_interval"]), "Includes segmentation; ignores word order"),
        ("Page check: 49 GT pages", "CER", _pct(_p["measured_cer"]), _ci(_p["measured_cer_interval"]), "Includes segmentation and leftover order error"),
        ("Page check projected to corpus", "SpACER", _pct(_p["projected_spacer"]), _ci(_p["projected_spacer_interval"]), "Fitted on 49 pages from 1869-70"),
        ("Page check projected to corpus", "CER", _pct(_p["projected_cer"]), _ci(_p["projected_cer_interval"]), "Fitted on 49 pages from 1869-70"),
    ], columns=["Estimate", "Metric", "Value", "95% interval", "Covers"])

    mo.vstack([
        mo.md("""
    ## Error of the dataset

    All on normalised text, so case and markup do not count. Intervals resample
    pages. The two page CER rows are a ceiling: regions are sorted into GT order
    first, but order mismatches inside a region remain.
    """),
        mo.ui.table(cer_table, selection=None, pagination=False),
        mo.md(
            f"Page check pairs were matched on text: median word-trigram overlap "
            f"{_p['median_overlap']:.2f}, and `gt_file_date_mapping.csv` differs on "
            f"{_p['mapping_disagreements']} pages. Disagreement against page CER: Spearman "
            f"{_p['spearman_disagreement_cer']:.2f}; against SpACER {_p['spearman_disagreement_spacer']:.2f}."
        ),
    ])
    return


@app.cell
def _(mo, page_check):
    mo.vstack([
        mo.md("Pages behind the page check, worst first."),
        mo.ui.table(
            page_check.sort_values("cer", ascending=False)[
                ["gt_page", "page_id", "overlap", "mapping_agrees", "spacer", "cer", "cer_raw_order", "page_disagreement", "any_loop"]
            ].round(4),
            selection=None,
        ),
    ])
    return


@app.cell
def _(dataset, mo, pd, summary):
    totals = pd.DataFrame(
        [
            ("Issues", summary["issues"]),
            ("Pages", summary["pages"]),
            ("Regions", summary["regions"]),
            ("Words", int(dataset.norm_words.sum())),
            ("Characters", int(dataset.norm_chars.sum())),
        ],
        columns=["Measure", "Total"],
    )
    _rows = "\n".join(f"{m} & {v:,} \\\\" for m, v in totals.itertuples(index=False))
    totals_latex = "\n".join([
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Measure & Total \\",
        r"\midrule",
        _rows,
        r"\bottomrule",
        r"\end{tabular}",
    ])
    mo.vstack([
        mo.md("## Size of the dataset\n\nAfter repair, on normalised text, so markup is not counted."),
        mo.ui.table(totals.assign(Total=totals.Total.map("{:,}".format)), selection=None, pagination=False),
        mo.md(f"```latex\n{totals_latex}\n```"),
    ])
    return


@app.cell
def _(dataset, mo, pd, summary):
    _by_label = dataset.groupby("label").agg(
        regions=("custom_id", "size"),
        loops=("flagged", "sum"),
        repaired=("repaired", "sum"),
        repair_impossible=("repair_failed", "sum"),
    ).reset_index()
    _by_label["loop_rate_%"] = (100 * _by_label.loops / _by_label.regions).round(2)
    _counts = pd.DataFrame([
        ("Loops detected", summary["loops"]),
        ("  hit the token cap", summary["loops_cap"]),
        ("  trigram rate only", summary["loops_trigram"]),
        ("Repaired", summary["repaired"]),
        ("Repair impossible (no clean sample)", summary["repair_failed"]),
        ("Regions replying that there is no text", summary["no_text_replies"]),
    ], columns=["", "Count"])
    mo.vstack([
        mo.md(
            "## Loops and repair\n\nWhere repair was impossible, the least repetitive of the "
            "greedy output and the samples is kept. Replies such as \"There is no text or "
            "content on this page\" are not loops and are left in place, marked `no_text_reply`."
        ),
        mo.ui.table(_counts, selection=None, pagination=False),
        mo.ui.table(_by_label, selection=None, pagination=False),
    ])
    return


@app.cell
def _(PRICE_PER_MILLION, mo, pd, summary):
    _t = summary["tokens"]
    _rows = [
        (name, t["prompt"], t["completion"], t["prompt"] + t["completion"])
        for name, t in [("Greedy", _t["greedy"]), ("k = 5 resample", _t["samples"])]
    ]
    tokens = pd.DataFrame(_rows, columns=["Pass", "Input", "Output", "Total"])
    tokens.loc[len(tokens)] = ["Both", *tokens[["Input", "Output", "Total"]].sum()]
    tokens["Cost (USD)"] = (tokens.Total / 1e6 * PRICE_PER_MILLION).round(2)
    mo.vstack([
        mo.md(f"## Tokens and cost\n\nAt ${PRICE_PER_MILLION:.2f} per million tokens, input and output alike."),
        mo.ui.table(
            tokens.assign(**{c: tokens[c].map("{:,}".format) for c in ["Input", "Output", "Total"]}),
            selection=None,
            pagination=False,
        ),
    ])
    return


@app.cell
def _(ROOT, html, issue_date, mo):
    def show_regions(rows, extra=None):
        """Each region's crop above its final text, with its identifiers."""
        cards = []
        for r in rows.itertuples():
            head = (
                f"**{r.custom_id}** · {r.label} · {issue_date.get(r.issue_folder, '?')} · "
                f"disagreement {r.disagreement:.4f}"
                + (" · repaired" if r.repaired else "")
                + (f" · {extra(r)}" if extra else "")
            )
            cards.append(mo.vstack([
                mo.md(head),
                mo.image(src=str(ROOT / r.crop_path)),
                mo.Html(f"<pre style='white-space: pre-wrap'>{html.escape(r.text[:3000])}</pre>"),
            ]))
        return mo.vstack(cards, gap=1.5) if cards else mo.md("Nothing to show.")

    return (show_regions,)


@app.cell
def _(dataset, mo):
    seed = mo.ui.number(value=0, label="seed")
    sample_size = mo.ui.number(value=200, start=10, stop=5000, step=10, label="sample size")
    end = mo.ui.dropdown(["top 10%", "bottom 10%"], value="top 10%", label="disagreement")
    labels = mo.ui.multiselect(sorted(dataset.label.unique()), value=sorted(dataset.label.unique()), label="labels")
    min_chars = mo.ui.number(value=0, start=0, step=50, label="minimum characters")
    mo.vstack([
        mo.md(
            "## Regions by disagreement\n\nA seeded random sample from each end. Ties are broken "
            "at random, which matters at the bottom, where about 30% of regions have exactly zero "
            "disagreement."
        ),
        mo.hstack([end, seed, sample_size]),
        mo.hstack([labels, min_chars]),
    ])
    return end, labels, min_chars, sample_size, seed


@app.cell
def _(dataset, end, labels, min_chars, mo, sample_size, seed):
    _shuffled = dataset.sample(frac=1, random_state=int(seed.value))
    _rank = _shuffled.disagreement.rank(method="first", pct=True)
    _decile = _shuffled[_rank > 0.9] if end.value == "top 10%" else _shuffled[_rank <= 0.1]
    _kept = _decile[_decile.label.isin(labels.value) & (_decile.norm_chars >= min_chars.value)]
    disagreement_sample = _kept.head(int(sample_size.value))
    region_page = mo.ui.number(value=1, start=1, stop=max(1, -(-len(disagreement_sample) // 10)), label="page of 10")
    mo.vstack([
        mo.md(f"{len(_decile):,} regions in this decile, {len(_kept):,} after filters, {len(disagreement_sample):,} sampled."),
        region_page,
    ])
    return disagreement_sample, region_page


@app.cell
def _(disagreement_sample, region_page, show_regions):
    _start = (int(region_page.value) - 1) * 10
    show_regions(disagreement_sample.iloc[_start : _start + 10])
    return


@app.cell
def _(DATA, dataset, issue_date, mo, pd, term_hits):
    import sys as _sys

    _sys.path.insert(0, str(DATA.parent.parent / "scripts" / "pipeline"))
    from terms import TERMS

    _final = term_hits[term_hits.source == "final"]
    _samples = term_hits[term_hits.source == "sample"]
    _n_regions = len(dataset)
    _million_words = dataset.norm_words.sum() / 1e6
    _per_region = _samples.groupby(["term", "custom_id"]).size()

    _rows = []
    for _term, (_, _kind) in TERMS.items():
        _f = set(_final[_final.term == _term].custom_id)
        _s = _per_region.get(_term, pd.Series(dtype=int))
        _rows.append({
            "term": _term,
            "kind": _kind,
            "regions, final text": len(_f),
            "per 100k regions": round(1e5 * len(_f) / _n_regions, 2),
            "per million words": round(len(_f) / _million_words, 3),
            "regions, any sample": len(_s),
            "final and any sample": len(_f & set(_s.index)),
            "sample reads": int(_s.sum()),
        })
    term_table = pd.DataFrame(_rows)
    _anach = term_table[term_table.kind != "Control"]
    _hit_regions = _final[_final.term.isin(_anach.term)].custom_id.nunique()

    # One row per region and term, with how many of its samples hold the term.
    term_rows = (
        term_hits.assign(in_final=term_hits.source == "final", in_sample=term_hits.source == "sample")
        .groupby(["custom_id", "term"], as_index=False)
        .agg(in_final=("in_final", "max"), samples=("in_sample", "sum"))
        .merge(dataset, on="custom_id")
    )
    term_rows["date"] = term_rows.issue_folder.map(issue_date)

    term_filter = mo.ui.dropdown(["all", *TERMS], value="all", label="term")
    where = mo.ui.dropdown(["final text", "samples only", "either"], value="final text", label="found in")
    mo.vstack([
        mo.md(
            f"## Anachronistic terms\n\n**{_hit_regions} of {_n_regions:,} regions** "
            f"({1e5 * _hit_regions / _n_regions:.1f} per 100,000) hold an anachronistic term in the final "
            "text. `telegraphy` is a control that should really be in the print, and is left out of that "
            "rate. No GT covers these regions, so a hit is a candidate to check against its crop, not a "
            "proven hallucination."
        ),
        mo.ui.table(term_table, selection=None, pagination=False),
        mo.hstack([term_filter, where]),
    ])
    return term_filter, term_rows, where


@app.cell
def _(mo, term_filter, term_rows, where):
    _t = term_rows if term_filter.value == "all" else term_rows[term_rows.term == term_filter.value]
    if where.value == "final text":
        _t = _t[_t.in_final]
    elif where.value == "samples only":
        _t = _t[~_t.in_final]
    term_view = _t.sort_values(["term", "date"])
    term_page = mo.ui.number(value=1, start=1, stop=max(1, -(-len(term_view) // 10)), label="page of 10")
    mo.vstack([mo.md(f"{len(term_view):,} hits."), term_page])
    return term_page, term_view


@app.cell
def _(DATA, mo, pd, show_regions, term_page, term_view):
    _start = (int(term_page.value) - 1) * 10
    _rows = term_view.iloc[_start : _start + 10]
    _samples = pd.read_parquet(
        DATA / "samples.parquet",
        filters=[("custom_id", "in", _rows.custom_id.unique().tolist())],
        columns=["custom_id", "sample", "text"],
    ) if len(_rows) else None
    mo.vstack([
        show_regions(_rows, extra=lambda r: f"{r.term}, in {r.samples} of {r.n_samples} samples"),
        mo.accordion({"Samples for these regions": mo.ui.table(_samples, selection=None)}) if _samples is not None else mo.md(""),
    ])
    return


if __name__ == "__main__":
    app.run()
