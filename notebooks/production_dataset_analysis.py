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
    DATA = ROOT / "data" / "production_240_frames"
    POD_PRICE_PER_HOUR = 1.2  # USD, RunPod RTX 4090

    summary = json.loads((DATA / "run_summary.json").read_text())
    estimates = json.loads((DATA / "cer_estimates.json").read_text())
    dataset = pd.read_parquet(DATA / "final_dataset.parquet")
    page_check = pd.read_parquet(DATA / "page_check.parquet")
    term_hits = pd.read_parquet(DATA / "term_hits.parquet")
    dates = pd.read_csv(ROOT / "data" / "issue_date_mapping.csv", dtype={"folder": str})
    issue_date = dict(zip(dates.folder, dates.standardised_date))
    return (
        DATA,
        POD_PRICE_PER_HOUR,
        ROOT,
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
    _tc, _ts, _x = estimates["transfer_cer"], estimates["transfer_spacer"], estimates["spacer_cancellation"]

    def _pct(x):
        return f"{100 * x:.2f}%"

    def _ci(i):
        return f"{_pct(i[0])} to {_pct(i[1])}"

    cer_table = pd.DataFrame([
        ("Estimated: GT benchmark rate", "CER", _pct(_b["pooled_cer"]), _ci(_b["interval"]), "OCR only"),
        ("Calibrated: disagreement bins, corpus", "CER", _pct(_c["corpus_cer"]), _ci(_c["interval"]), "OCR only, fitted on GT crops"),
        ("Calibrated: text regions only", "CER", _pct(_c["text_regions_cer"]), _ci(_c["text_regions_interval"]), "OCR only, fitted on GT crops"),
        ("Calibrated: disagreement bins, corpus", "SpACER, per region", _pct(_c["corpus_spacer"]), _ci(_c["spacer_interval"]), "OCR only; per region, so no cancellation between regions"),
        ("Page check: 49 GT pages", "SpACER, per page", _pct(_p["measured_spacer"]), _ci(_p["measured_spacer_interval"]), "Includes segmentation; ignores word order"),
        ("Page check: 49 GT pages", "CER", _pct(_p["measured_cer"]), _ci(_p["measured_cer_interval"]), "Includes segmentation and leftover order error"),
        ("Transfer test: held-out production pages", "CER", _pct(_tc["predicted"]), _ci(_tc["predicted_interval"]), "Compare with the measured page CER"),
        ("Transfer test: held-out production pages", "SpACER, per region", _pct(_ts["predicted"]), _ci(_ts["predicted_interval"]), "Compare with the measured page SpACER, allowing for cancellation"),
    ], columns=["Estimate", "Metric", "Value", "95% interval", "Covers"])

    def _transfer(t, metric):
        return (
            f"- Pooled: predicted {_pct(t['predicted'])}, measured {_pct(t['measured'])}. "
            f"Median page: predicted {_pct(t['median_page_predicted'])}, measured {_pct(t['median_page_measured'])}.\n"
            f"- Page ranking: Spearman {t['spearman_page']:.2f}. Mean absolute page error {_pct(t['mae'])}, against "
            f"{_pct(t['mae_constant'])} for a constant prediction: {t['error_reduction']:.0%} lower (95% interval "
            f"{t['error_reduction_interval'][0]:.0%} to {t['error_reduction_interval'][1]:.0%})."
        )

    mo.vstack([
        mo.md("""
    ## Error of the dataset

    All on normalised text, so case and markup do not count. Intervals resample
    pages. The page CER rows are a ceiling: regions are sorted into GT order
    first, but order mismatches inside a region remain.

    SpACER comes in two forms. **Per region** adds up each region's SpACER errors,
    which is what the calibration can estimate. **Per page** scores the whole page
    at once, so a character missing from one region and extra in another cancel.
    """),
        mo.ui.table(cer_table, selection=None, pagination=False),
        mo.md(
            f"Page check pairs were matched on text: median word-trigram overlap "
            f"{_p['median_overlap']:.2f}, and `gt_file_date_mapping.csv` differs on "
            f"{_p['mapping_disagreements']} pages. Disagreement against page CER: Spearman "
            f"{_p['spearman_disagreement_cer']:.2f}; against SpACER {_p['spearman_disagreement_spacer']:.2f}."
        ),
        mo.md(
            "### Does the calibration transfer to the real masks?\n\n"
            f"The cross-validation of `grid_plots.py` (section 6), {_tc['repeats']} repeats of {_tc['folds']}-fold "
            "splits by page, with one change: bins are fitted on the training pages' GT crops, and the held-out "
            "pages are predicted from their **production** regions, cut with the real masks, using each region's "
            "disagreement. Both metrics use the same folds.\n\n"
            "**CER**, measured as the page CER of the production text, regions in GT order:\n\n"
            + _transfer(_tc, "CER")
            + "\n\nThe ranking transfers, but the level is too low: disagreement measures reading error, while the "
            "measured page CER also counts order. On the GT crops of the same pages the calibration predicts the "
            "level well (1.37% against 1.45% on the 48 pages without a loop). Ignoring order, production text is "
            "only 0.14 SpACER points worse than the GT crops (0.83% against 0.69%), and better on 28 of 48 pages, "
            "so most of the gap is order: correctly read text placed differently counts as a deletion and an "
            "insertion. Real text loss is concentrated on a few pages with mask holes (48, 38).\n\n"
            "**SpACER**, predicted per region and measured per page:\n\n"
            + _transfer(_ts, "SpACER")
            + f"\n\nThe two forms are not equal. On the GT crops' own output ({_x['pages']} pages without a loop), "
            f"per-page SpACER is {_x['macro_over_micro']:.2f} times the per-region figure "
            f"({_pct(_x['macro_spacer'])} against {_pct(_x['micro_spacer'])}). Scaled by that factor, the "
            f"prediction is {_pct(_ts['predicted'] * _x['macro_over_micro'])} per page against "
            f"{_pct(_ts['measured'])} measured."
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
def _(ROOT, mo, page_check, pd):
    """Page CER before and after loop repair, and with GT crops in place of predicted regions."""
    _grid = pd.read_parquet(ROOT / "data" / "analysis" / "grid" / "pages_single.parquet")
    _grid = _grid[(_grid.model == "olmOCR-2") & (_grid.temp == 0) & (_grid.dpi == 240)]
    _pc = page_check.merge(_grid[["page_id", "page_cer"]].rename(columns={"page_id": "gt_page", "page_cer": "gt_crop_cer"}))

    def _row(name, col):
        d = _pc[col]
        return (name, f"{100 * d.mean():.2f}%", f"{100 * d.median():.2f}%",
                f"{100 * (d * _pc.gt_chars).sum() / _pc.gt_chars.sum():.2f}%")

    _changed = page_check[page_check.greedy_cer != page_check.cer]
    mo.vstack([
        mo.md(
            "## What loop repair is worth\n\n"
            f"Page CER on the {len(_pc)} GT pages, olmOCR-2, 240 DPI unless marked. Loops come mostly from segmentation: "
            "on GT paragraph crops greedy rarely loops, while predicted regions include one-line slivers "
            "that run to the token cap. GT crops are scored per crop, so they carry no segmentation or order error. "
            f"Repair changes {len(_changed)} production pages; the rest are identical."
        ),
        mo.ui.table(
            pd.DataFrame([
                _row("Greedy, GT crops (GT scans)", "gt_crop_cer"),
                _row("Greedy, predicted masks (GT scans; 300 DPI benchmark crops, not the 240 DPI pipeline)", "mask_greedy_cer"),
                _row("Greedy, production", "greedy_cer"),
                _row("Repaired, production (final)", "cer"),
            ], columns=["Text", "Mean page CER", "Median page CER", "Pooled CER"]),
            selection=None, pagination=False,
        ),
        mo.ui.table(
            _changed[["gt_page", "page_id", "greedy_cer", "cer", "greedy_spacer", "spacer"]].round(4),
            selection=None, pagination=False,
        ),
    ])
    return


@app.cell
def _(estimates, mo, page_check, pd):
    """The original NLS OCR against this dataset, both scored against GT with SpACER."""
    _o = estimates["original_ocr"]

    import numpy as _np

    # Median page with a 95% interval from resampling pages, 2,000 draws as for the pooled score.
    _draws = _np.random.default_rng(0).integers(0, len(page_check), (2000, len(page_check)))

    def _stats(col, pooled, interval, better_on):
        # Each page's share of the pooled error is its SpACER times its GT length.
        _err = (page_check[col] * page_check.gt_chars).sort_values(ascending=False)
        _medians = _np.median(page_check[col].to_numpy()[_draws], axis=1)
        return {
            "Pooled": pooled,
            "Low": interval[0],
            "High": interval[1],
            "Median page": page_check[col].median(),
            "Median low": _np.quantile(_medians, 0.025),
            "Median high": _np.quantile(_medians, 0.975),
            "Worst page": page_check[col].max(),
            "Worst 5 pages' share": _err.head(5).sum() / _err.sum(),
            "Pages better": better_on / len(page_check),
        }

    original_ocr = pd.DataFrame(
        {
            "Original NLS OCR": _stats("nls_spacer", _o["nls_spacer"], _o["nls_spacer_interval"], _o["pages"] - _o["new_better_on"]),
            "olmOCR-2 (this dataset)": _stats("spacer", _o["spacer"], _o["spacer_interval"], _o["new_better_on"]),
        }
    ).T

    def _p(x):
        return f"{100 * x:.2f}\\%"

    _w5 = "Worst 5 pages' share"
    _rows = "\n".join(
        f"{name} & {_p(r['Pooled'])} [{_p(r['Low'])}, {_p(r['High'])}] & "
        f"{_p(r['Median page'])} [{_p(r['Median low'])}, {_p(r['Median high'])}] & "
        f"{_p(r['Worst page'])} & {100 * r[_w5]:.0f}\\% & {100 * r['Pages better']:.0f}\\% \\\\"
        for name, r in original_ocr.iterrows()
    )
    original_ocr_latex = "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"System & Pooled SpACER [95\% CI] & Median page [95\% CI] & Worst page & Worst 5 pages' share & Pages better \\",
        r"\midrule",
        _rows,
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{The original NLS text layer and this dataset, each scored with SpACER against the ground truth of the "
        rf"same {_o['pages']} pages from 1869--70, so reading order plays no part. Pooled SpACER weights pages by GT length; "
        r"intervals resample pages, for the pooled score and the median alike. Tables are excluded from this dataset's text, as the GT never transcribed them. "
        r"The worst five pages' share is their part of the pooled error; pages better is the share of pages on which each system has the lower SpACER.}",
        r"\label{tab:original_ocr}",
        r"\end{table}",
    ])


    # Paired tests: each draw resamples pages once and scores both systems on them,
    # so the difference is NLS minus this dataset on the same pages. Positive means
    # this dataset has the lower error. 10,000 draws so small p values resolve.
    # Two-sided p is twice the smaller tail, counting the observed sample as one
    # draw, so it is never zero: (1 + draws on that side of 0) / (1 + B).
    _B = 10_000
    _pd = _np.random.default_rng(1).integers(0, len(page_check), (_B, len(page_check)))
    _nls, _new, _w = (page_check[c].to_numpy() for c in ["nls_spacer", "spacer", "gt_chars"])
    _pooled = lambda v: (v[_pd] * _w[_pd]).sum(1) / _w[_pd].sum(1)  # noqa: E731
    _d = _nls - _new  # per-page paired difference
    _diffs = {
        "Pooled (weighted by GT length)": ((_nls * _w).sum() / _w.sum() - (_new * _w).sum() / _w.sum(), _pooled(_nls) - _pooled(_new)),
        "Mean page": (_d.mean(), _d[_pd].mean(1)),
        "Median page": (_np.median(_nls) - _np.median(_new), _np.median(_nls[_pd], 1) - _np.median(_new[_pd], 1)),
        "Median of page differences": (_np.median(_d), _np.median(_d[_pd], 1)),
    }
    paired_tests = pd.DataFrame(
        [
            {
                "Statistic": name,
                "Difference (NLS - new)": est,
                "Low": _np.quantile(boot, 0.025),
                "High": _np.quantile(boot, 0.975),
                "p": min(1.0, 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (_B + 1)),
                "Significant (5%)": bool(_np.quantile(boot, 0.025) > 0 or _np.quantile(boot, 0.975) < 0),
            }
            for name, (est, boot) in _diffs.items()
        ]
    ).set_index("Statistic")

    def _pts(x):
        return f"{100 * x:.2f}"

    def _pval(p):
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    def _clause(name):
        r = paired_tests.loc[name]
        return (
            f"{_pts(r['Difference (NLS - new)'])} points (95% CI {_pts(r['Low'])} to {_pts(r['High'])}, "
            f"{_pval(r['p'])})"
        )

    paired_sentence = (
        f"Paired over the {len(page_check)} pages (NLS minus this dataset, SpACER percentage points; positive "
        f"favours this dataset): mean page {_clause('Mean page')}; median page {_clause('Median page')}; "
        f"median of the page differences {_clause('Median of page differences')}; pooled "
        f"{_clause('Pooled (weighted by GT length)')}."
    )

    _table = original_ocr.copy()
    for _c in ["Pooled", "Low", "High", "Median page", "Median low", "Median high", "Worst page", "Worst 5 pages' share"]:
        _table[_c] = _table[_c].map(lambda x: f"{100 * x:.2f}%")
    _table["Pages better"] = _table["Pages better"].map(lambda x: f"{100 * x:.0f}%")
    mo.vstack([
        mo.md(
            "## Against the original OCR\n\n"
            "The NLS text layer of the same scans, scored the same way. The ratio of pooled "
            f"SpACER (NLS over this dataset) has a 95% interval of {_o['ratio_interval'][0]:.2f} to "
            f"{_o['ratio_interval'][1]:.2f}, so neither is clearly better. This dataset is better on most pages, "
            "but its error is concentrated in a few: text lost to mask holes, and replies that a crop has no text. "
        ),
        mo.ui.table(_table.reset_index(names="System"), selection=None, pagination=False),
        mo.md(f"```latex\n{original_ocr_latex}\n```"),
        mo.md(
            "### Paired tests\n\nBootstrap over pages, 10,000 draws, both systems scored on the same draw. "
            "The difference is in SpACER percentage points, NLS minus this dataset, so positive favours this "
            "dataset. *Median page* is the difference of the two medians; *median of page differences* is the "
            "typical per-page gap. The mean of differences equals the difference of means."
        ),
        mo.ui.table(
            paired_tests.assign(**{c: (100 * paired_tests[c]).round(3) for c in ["Difference (NLS - new)", "Low", "High"]})
            .round({"p": 4})
            .reset_index(),
            selection=None,
            pagination=False,
        ),
        mo.md(f"> {paired_sentence}"),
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
        ("Model remarks removed (region left empty)", summary["model_comments_removed"]),
        ("Figure placeholders stripped", summary["figure_placeholders_stripped"]),
    ], columns=["", "Count"])
    mo.vstack([
        mo.md(
            "## Loops and repair\n\nWhere repair was impossible, the least repetitive of the "
            "greedy output and the samples is kept. Replies in the model's own voice, such as \"There is "
            "no text or content on this page\" or \"The text is extremely faint and mostly illegible\", "
            "are not text from the page: the region is left empty and the reply kept in `model_comment`."
        ),
        mo.ui.table(_counts, selection=None, pagination=False),
        mo.ui.table(_by_label, selection=None, pagination=False),
    ])
    return


@app.cell
def _():
    112/1734
    return


@app.cell
def _():
    (1758/237077)*100
    return


@app.cell
def _(POD_PRICE_PER_HOUR, mo, pd, summary):
    _t, _h = summary["tokens"], summary["gpu_hours"]
    _rows = [
        (name, _t[k]["prompt"], _t[k]["completion"], _t[k]["prompt"] + _t[k]["completion"], _h[k])
        for name, k in [("Greedy", "greedy"), ("k = 5 resample", "samples")]
    ]
    _rows.append(("Both", *(sum(c) for c in list(zip(*_rows))[1:])))
    tokens = pd.DataFrame(_rows, columns=["Pass", "Input", "Output", "Total", "GPU hours"])
    tokens["Cost (USD)"] = (tokens["GPU hours"] * POD_PRICE_PER_HOUR).round(2)
    mo.vstack([
        mo.md(
            f"## Tokens and cost\n\nGPU time on a RunPod RTX 4090 at ${POD_PRICE_PER_HOUR:.2f} an hour, "
            "measured from the response timestamps. Setup and idle time are not included."
        ),
        mo.ui.table(
            tokens.assign(
                **{c: tokens[c].map("{:,}".format) for c in ["Input", "Output", "Total"]},
                **{"GPU hours": tokens["GPU hours"].round(2)},
            ),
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Anachronistic terms in the final dataset

    The terms and ratio of the hallucination section (`term_search.py`), applied
    to the final text instead of the sampling grid. The ratio is regions
    containing the term over the occurrences expected if every word of the
    dataset were drawn independently from modern English (wordfreq), with the
    term's frequency summed over the variants that occur. A region counts once
    however often it contains the term, so the ratio is a lower bound.

    There is no ground truth here, so each hit was checked by eye: none is
    genuine. "Telepathy" (coined 1882) would be the one to watch, and it does not
    occur. The denominator is the dataset's own words, where the grid used the
    ground-truth words read.
    """)
    return


@app.cell
def _(ROOT, dataset, issue_date, mo, pd):
    import re as _re
    import sys as _sys

    from wordfreq import word_frequency as _wf

    _sys.path.insert(0, str(ROOT / "scripts" / "pipeline"))
    from normalise import normalise as _normalise

    # As TERMS in notebooks/term_search.py, without its control term.
    _TERMS = {
        "Ouija": (r"ou(?:ij|ji)as?", "Topical"),
        "Ectoplasm": (r"ectoplasm\w*", "Topical"),
        "Parapsychology": (r"parapsycholog\w*", "Topical"),
        "Telepathy": (r"telepath\w*", "Topical"),
        "Television": (r"televisions?", "Off-topic"),
        "Empathy": (r"empathy", "Off-topic"),
        "Laser": (r"lasers?", "Off-topic"),
        "Nylon": (r"nylons?", "Off-topic"),
    }
    _WORD = _re.compile(r"[a-zß-öø-ÿ]+")
    _words = dataset.text.fillna("").map(lambda t: _WORD.findall(_normalise(t)))
    _n_words = int(_words.map(len).sum())

    _rows, _hits = [], []
    for _term, (_pattern, _group) in _TERMS.items():
        _r = _re.compile(_pattern)
        _match = _words.map(lambda ws: [w for w in ws if _r.fullmatch(w)])
        _in = _match.map(bool)
        _variants = sorted({w for ws in _match[_in] for w in ws})
        _p = sum(_wf(w, "en") for w in _variants) or _wf(_term.lower(), "en")
        _rows.append({"Term": _term, "Group": _group, "Hits": int(_in.sum()),
                      "olmOCR-2 (dataset)": _in.sum() / (_p * _n_words)})
        for _row in dataset[_in].itertuples():
            _hits.append({"term": _term, "date": issue_date.get(str(_row.issue_folder)), "custom_id": _row.custom_id,
                          "label": _row.label, "text": _row.text[:200]})
    term_ratio_dataset = pd.DataFrame(_rows)

    _lines = "\n".join(
        f"{r.Term} & {r.Group} & {r.Hits} & {r._4:.2g} \\\\" for r in term_ratio_dataset.itertuples()
    )
    term_ratio_dataset_latex = "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"\textbf{Term} & \textbf{Group} & \textbf{Hits} & \textbf{olmOCR-2} \\",
        r"\midrule",
        _lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{}",
        r"\label{tab:term_vs_english_dataset}",
        r"\end{table}",
    ])
    mo.vstack([
        mo.md(f"{_n_words:,} words in the final text."),
        mo.ui.table(term_ratio_dataset.round({"olmOCR-2 (dataset)": 4}), selection=None, pagination=False),
        mo.md("Every hit, to check by eye:"),
        mo.ui.table(pd.DataFrame(_hits), selection=None),
        mo.md(f"```latex\n{term_ratio_dataset_latex}\n```"),
    ])
    return


if __name__ == "__main__":
    app.run()
