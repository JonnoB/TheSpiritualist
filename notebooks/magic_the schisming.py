# Runs in the project venv, like notebooks/dataset_analysis.py:
#
#     marimo edit notebooks/magic_mentions.py
#
# No PEP-723 header, so marimo will not offer to sandbox it. Everything it needs
# (pandas, seaborn, matplotlib) is in the project venv already.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reading the "magic" articles

    `dataset_analysis.py` counts keywords per issue and shows a jump in *magic*.
    This notebook is the follow-up: it pulls every article in the corpus that says
    *magic*, so the ones behind a spike can actually be read, and flags the
    vocabulary that would place a given article in the 1875 split between the
    spiritualists and the emerging occultists — Olcott, Blavatsky, the *Banner of
    Light*, the Theosophical Society, "elementaries", "adepts".

    The default window is **September–December 1875**. Nothing below hardcodes it
    beyond the initial value of the date picker.

    Extraction is expensive (236k regions, normalised and regrouped), so it runs
    once and is cached to `data/production/magic_mentions.parquet`. Re-running or
    tweaking the notebook reads the parquet back; flip `REBUILD` to rebuild it.

    **Grain.** The corpus is regions, but an article is what you read, so regions
    are regrouped into articles first: within a page, a `headline` region that does
    not follow another headline starts a new article, and the `text`, `list` and
    `table` regions after it in reading order are its body. Running heads (`header`)
    are dropped. Articles that continue across a page break come out as two
    articles — the corpus carries no continuation marker to join them on.
    """)
    return


@app.cell
def _():
    import html
    import re
    import unicodedata
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    return Path, html, mo, pd, plt, re, unicodedata


@app.cell
def _():
    """What counts as a mention, and what counts as corroborating vocabulary."""

    # Wider than the keyword notebook's `\bmagic\b`: that pattern is what produced
    # the spike, but "magical", "magician" and "art magic" belong to the same
    # argument. The exact surface form is kept on every row, and `strict` marks the
    # ones the original count would have seen.
    MAGIC = r"magic\w*"

    # The 1875 vocabulary. Counted per article, over the whole article, so a hit
    # means the word shares an article with a mention of magic -- not that it sits
    # next to it.
    CONTEXT_TERMS = {
        "olcott": r"olcott",
        "blavatsky": r"blavatsk\w*",
        "banner_of_light": r"banner of light",
        "theosophy": r"theosoph\w*",
        "elementaries": r"elementar\w*",
        "adept": r"adepts?",
        "occult": r"occult\w*",
        "kabbalah": r"(?:kabbal|cabbal)\w*",
        "katie_king": r"katie king",
        "holmes": r"holmes",
    }

    # The four terms the schism hypothesis actually rests on; the rest are
    # supporting. Used for the "corroborated" filter below.
    SCHISM_TERMS = ["olcott", "blavatsky", "banner_of_light", "theosophy"]

    # Same guard as the keyword notebook: a region cannot hold more text than its
    # pixels allow, and one collapsed decode can dominate a count on its own.
    CHARS_PER_MPX_MAX = 10_000

    # Characters either side of a match in the concordance.
    KWIC_WIDTH = 90

    # A headline that comes back issue after issue is standing matter -- the book
    # adverts, the subscription notice, the contents block -- not an article
    # someone wrote that week. Nearly half the 1875 mentions of magic are book
    # titles in the "BOOKS ON SPIRITUALISM..." advert, which recurs in 20 issues.
    RECUR_MIN = 10
    return (
        CHARS_PER_MPX_MAX,
        CONTEXT_TERMS,
        KWIC_WIDTH,
        MAGIC,
        RECUR_MIN,
        SCHISM_TERMS,
    )


@app.cell
def _(Path):
    """Paths, and the switch that forces the extraction to run again."""
    ROOT = Path(__file__).resolve().parent.parent
    DATASET = ROOT / "data/production/final_dataset.parquet"
    DATES = ROOT / "data/issue_date_mapping.csv"
    KEYWORD_COUNTS = ROOT / "data/production/keyword_counts_by_issue.csv"
    CACHE = ROOT / "data/production/magic_mentions.parquet"
    FIG_DIR = ROOT / "data/figures"

    REBUILD = False
    return CACHE, DATASET, DATES, FIG_DIR, KEYWORD_COUNTS, REBUILD


@app.cell
def _(CHARS_PER_MPX_MAX, CONTEXT_TERMS, KWIC_WIDTH, MAGIC, re, unicodedata):
    """The extraction itself, as one function so the cache cell can skip it."""

    def readable(text: str) -> str:
        """Region text as prose: markup out, hyphenation healed, case kept.

        The keyword notebook lowercases and strips accents as well, because it only
        ever counts. Here the text is going to be read, so only the three things
        that would break a word-boundary search are undone:

        * **HTML.** olmOCR renders tables as HTML, so tags sit inside the text and
          inside word boundaries.
        * **Hyphenation.** Newsprint breaks words at line ends, so "magi-\\ncian"
          would hide a match.
        * **Line wrapping.** Column breaks land mid-sentence; collapsing whitespace
          reflows the paragraph.
        """
        text = re.sub(r"<[^>]+>", " ", str(text))
        text = re.sub(r"-\n(\w)", r"\1", text)
        text = unicodedata.normalize("NFKC", text)
        return re.sub(r"\s+", " ", text).strip()

    def build_magic_mentions(pd, dataset, dates_csv):
        df = pd.read_parquet(
            dataset,
            columns=[
                "custom_id", "page_id", "issue_folder", "raw_path",
                "label", "read_order", "crop_w", "crop_h", "text",
            ],
        )

        # Same date source as every other notebook: the parsed NLS inventory,
        # which carries the manual correction for issue 238.
        issue_dates = pd.read_csv(dates_csv, dtype={"folder": str})[
            ["folder", "standardised_date", "date_precision", "issue_number"]
        ]
        issue_dates["date"] = pd.to_datetime(
            issue_dates["standardised_date"], format="ISO8601"
        )
        df = df.merge(
            issue_dates.rename(columns={"folder": "issue_folder"}),
            on="issue_folder",
            how="left",
        )
        assert df["date"].notna().all(), "some regions have no issue date"

        n_all = len(df)
        _chars_per_mpx = df.text.str.len() / ((df.crop_w * df.crop_h) / 1e6)
        df = df[_chars_per_mpx <= CHARS_PER_MPX_MAX]
        print(f"dropped {n_all - len(df)} collapsed region(s), kept {len(df):,}")

        # Reading order is (issue, page, read_order). page_id is a fixed-width NLS
        # identifier that ascends through the issue, so it sorts as a string.
        df = df.sort_values(
            ["issue_folder", "page_id", "read_order"], ignore_index=True
        )
        df["prose"] = df.text.map(readable)

        # An article starts at a headline that does not follow another headline,
        # so a title and its standfirst stay together instead of splitting.
        _is_head = df.label.eq("headline")
        _starts = _is_head & ~_is_head.groupby(df.page_id).shift(fill_value=False)
        df["article_id"] = (
            df.page_id + "-" + _starts.groupby(df.page_id).cumsum().astype(str).str.zfill(2)
        )

        body = df[~df.label.isin(["headline", "header", "image"])]
        articles = (
            body.groupby("article_id", as_index=False)
            .agg(
                issue_folder=("issue_folder", "first"),
                issue_number=("issue_number", "first"),
                date=("date", "first"),
                page_id=("page_id", "first"),
                raw_path=("raw_path", "first"),
                read_order=("read_order", "first"),
                n_regions=("prose", "size"),
                body=("prose", lambda s: "\n\n".join(s)),
            )
        )
        headlines = (
            df[_is_head].groupby("article_id")["prose"].apply(" — ".join).rename("headline")
        )
        articles = articles.merge(headlines, on="article_id", how="left")
        articles["headline"] = articles["headline"].fillna("[no headline]")
        articles["article_text"] = articles.headline + "\n\n" + articles.body
        print(f"{len(articles):,} articles across {articles.issue_folder.nunique()} issues")

        # How many issues carry this headline. Counted over every article in the
        # corpus, not just the ones that say magic, so the denominator is right.
        # Matched on a squashed prefix, because OCR varies in the tail of a long
        # advert headline. Articles whose headline was never segmented share the
        # "[no headline]" placeholder and are not standing matter, so they are
        # pinned to 1 rather than being counted as the largest recurring block.
        _key = (
            articles.headline.str.lower()
            .str.replace(r"[^a-z0-9 ]", "", regex=True)
            .str.slice(0, 50)
            .str.strip()
        )
        articles["headline_recurs"] = _key.map(
            articles.groupby(_key).issue_folder.nunique()
        ).where(articles.headline.ne("[no headline]"), 1)

        # Only the articles that say magic go any further.
        hits = articles[articles.article_text.str.contains(MAGIC, case=False, regex=True)].copy()
        hits["n_magic"] = hits.article_text.str.count(rf"\b{MAGIC}\b", flags=re.I)
        hits = hits[hits.n_magic > 0].reset_index(drop=True)

        lower = hits.article_text.str.lower()
        for _name, _pattern in CONTEXT_TERMS.items():
            hits[_name] = lower.str.count(rf"\b{_pattern}\b")
        print(f"{len(hits):,} articles mention magic ({int(hits.n_magic.sum()):,} mentions)")

        # One row per mention, carrying its article with it. The article text is
        # repeated across an article's mentions; parquet's dictionary encoding
        # absorbs that, and it keeps the cache to a single self-contained table.
        _pattern = re.compile(rf"\b{MAGIC}\b", re.I)
        rows = []
        for _i, _art in hits.iterrows():
            for _m in _pattern.finditer(_art.article_text):
                _s, _e = _m.span()
                rows.append(
                    {
                        "article_id": _art.article_id,
                        "surface": _m.group(0),
                        "strict": _m.group(0).lower() == "magic",
                        "pos": _s,
                        "before": _art.article_text[max(0, _s - KWIC_WIDTH):_s].replace("\n", " "),
                        "match": _m.group(0),
                        "after": _art.article_text[_e:_e + KWIC_WIDTH].replace("\n", " "),
                    }
                )

        mentions = (
            pd.DataFrame(rows)
            .merge(hits.drop(columns=["body"]), on="article_id", how="left")
            .sort_values(["date", "page_id", "read_order", "pos"], ignore_index=True)
        )
        mentions["kwic"] = (
            "…" + mentions.before + " [" + mentions.match + "] " + mentions.after + "…"
        )
        return mentions

    return (build_magic_mentions,)


@app.cell
def _(CACHE, DATASET, DATES, REBUILD, build_magic_mentions, pd):
    """Load the cache, or build it once and write it."""
    if CACHE.exists() and not REBUILD:
        mentions = pd.read_parquet(CACHE)
        print(f"loaded {len(mentions):,} mentions from {CACHE.name}")
    else:
        mentions = build_magic_mentions(pd, DATASET, DATES)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        mentions.to_parquet(CACHE, index=False)
        print(f"wrote {len(mentions):,} mentions -> {CACHE}")

    print(
        f"{mentions.article_id.nunique():,} articles, "
        f"{mentions.date.min():%Y-%m-%d} to {mentions.date.max():%Y-%m-%d}, "
        f"{int(mentions.strict.sum()):,} of {len(mentions):,} are the bare word"
    )
    return (mentions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Where the mentions are
    """)
    return


@app.cell
def _(FIG_DIR, KEYWORD_COUNTS, mentions, pd, plt):
    """Magic across the whole run, with the window under inspection shaded.

    Rate per million words rather than raw counts, because issues differ in
    length, and it is the series the keyword notebook plots — this is the same
    curve, drawn large enough to locate a spike on a calendar. The rates are read
    from `keyword_counts_by_issue.csv` when it is there; without it the raw
    per-issue mention count is plotted instead, which is honest but length-biased.
    """
    if KEYWORD_COUNTS.exists():
        _series = pd.read_csv(KEYWORD_COUNTS, parse_dates=["date"])
        _series = _series[_series.keyword == "magic"].sort_values("date")
        _y, _label = "per_million_words", "mentions per million words"
    else:
        _series = (
            mentions.groupby("date", as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        _y, _label = "count", "mentions per issue (not length-adjusted)"

    _fig, _ax = plt.subplots(figsize=(9, 3.4))
    _ax.axvspan(
        pd.Timestamp("1875-09-01"),
        pd.Timestamp("1875-12-31"),
        color="#e8a33d",
        alpha=0.18,
        lw=0,
        zorder=0,
    )
    _ax.plot(_series.date, _series[_y], color="#4a6fa5", lw=1.6)
    _ax.annotate(
        "Sep–Dec 1875",
        xy=(pd.Timestamp("1875-11-01"), _ax.get_ylim()[1]),
        xytext=(0, -10),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8,
        color="#8a6320",
    )
    _ax.set_xlabel("")
    _ax.set_ylabel(_label)
    _ax.set_title("“magic” across the run of The Spiritualist")
    _fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _fig.savefig(FIG_DIR / "magic_timeseries.png", dpi=200)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The window

    Set the range and the two filters: whether to drop standing matter — the
    book adverts, whose stock and titles put *magic* in the paper every week
    without anyone arguing about it — and whether to keep only the articles
    that also name one of Olcott, Blavatsky, the *Banner of Light* or
    theosophy. Everything below follows these controls.
    """)
    return


@app.cell
def _(mo):
    window = mo.ui.date_range(
        start="1869-11-19",
        stop="1882-12-31",
        value=("1875-09-01", "1875-12-31"),
        label="issue date",
    )
    drop_standing = mo.ui.switch(value=True, label="drop standing matter")
    corroborated_only = mo.ui.switch(label="only articles naming a schism figure")
    mo.hstack(
        [window, drop_standing, corroborated_only], justify="start", gap=2, wrap=True
    )
    return corroborated_only, drop_standing, window


@app.cell
def _(
    RECUR_MIN,
    SCHISM_TERMS,
    corroborated_only,
    drop_standing,
    mentions,
    pd,
    window,
):
    """Apply the controls once; every cell below reads `win`."""
    _lo, _hi = (pd.Timestamp(_d) for _d in window.value)
    win = mentions[mentions.date.between(_lo, _hi)].copy()
    win["schism_terms"] = win[SCHISM_TERMS].sum(axis=1)
    win["standing"] = win.headline_recurs >= RECUR_MIN

    _n_all = len(win)
    if drop_standing.value:
        win = win[~win.standing]
    if corroborated_only.value:
        win = win[win.schism_terms > 0]
    win = win.reset_index(drop=True)
    print(f"{len(win)} of {_n_all} mentions in the window kept")
    return (win,)


@app.cell(hide_code=True)
def _(CONTEXT_TERMS, SCHISM_TERMS, mo, win, window):
    """Does the co-occurrence hold up in the selected window?"""
    _lo, _hi = window.value
    _arts = win.drop_duplicates("article_id")
    _n_arts = len(_arts)

    if _n_arts == 0:
        _body = "No article in this window mentions magic."
    else:
        _rows = "\n".join(
            f"| {'**' if _t in SCHISM_TERMS else ''}{_t.replace('_', ' ')}"
            f"{'**' if _t in SCHISM_TERMS else ''} "
            f"| {int(_arts[_t].sum())} "
            f"| {int((_arts[_t] > 0).sum())} "
            f"| {100 * (_arts[_t] > 0).mean():.0f}% |"
            for _t in CONTEXT_TERMS
        )
        _body = (
            f"**{len(win)} mentions of magic in {_n_arts} articles**, "
            f"{_lo} to {_hi}. "
            f"{int((_arts.schism_terms > 0).sum())} of those articles "
            f"({100 * (_arts.schism_terms > 0).mean():.0f}%) also name Olcott, "
            "Blavatsky, the *Banner of Light* or theosophy.\n\n"
            "| term | mentions | articles | share of articles |\n"
            "|---|---:|---:|---:|\n" + _rows
        )

    mo.md("### Co-occurrence\n\n" + _body)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Concordance

    Every mention in the window with its immediate context, for a first pass.
    The reader below is the one to use for a whole article.
    """)
    return


@app.cell
def _(mo, win):
    mo.ui.table(
        win[["date", "issue_number", "page_id", "headline", "kwic", "schism_terms"]].assign(
            date=win.date.dt.strftime("%Y-%m-%d"),
            headline=win.headline.str.slice(0, 60),
        ),
        selection=None,
        page_size=25,
        wrapped_columns=["kwic"],
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The articles

    Pick a row to read it in full underneath. Sorted by date; `n_magic` is the
    mentions in that article, `schism_terms` the hits on the four names.
    """)
    return


@app.cell
def _(mo, win):
    _arts = (
        win.drop_duplicates("article_id")
        .sort_values(["date", "page_id", "read_order"], ignore_index=True)
    )
    article_table = mo.ui.table(
        _arts[
            [
                "date", "issue_number", "page_id", "headline", "n_magic",
                "schism_terms", "olcott", "blavatsky", "banner_of_light",
                "theosophy", "headline_recurs", "n_regions", "article_id",
            ]
        ].assign(date=_arts.date.dt.strftime("%Y-%m-%d")),
        selection="single",
        page_size=20,
        initial_selection=[0] if len(_arts) else None,
        wrapped_columns=["headline"],
    )
    article_table
    return (article_table,)


@app.cell
def _(CONTEXT_TERMS, MAGIC, article_table, html, mo, re, win):
    """Render the selected article, with magic and the context terms marked."""
    _sel = article_table.value

    if _sel is None or len(_sel) == 0:
        _view = mo.md("*Select an article above.*")
    else:
        _row = win[win.article_id == _sel["article_id"].iloc[0]].iloc[0]

        _marker = re.compile(
            rf"(?P<magic>\b{MAGIC}\b)|(?P<ctx>"
            + "|".join(rf"\b{_p}\b" for _p in CONTEXT_TERMS.values())
            + ")",
            re.I,
        )

        def _mark(text: str) -> str:
            _out, _last = [], 0
            for _m in _marker.finditer(text):
                _out.append(html.escape(text[_last:_m.start()]))
                _colour = "#f7d060" if _m.lastgroup == "magic" else "#bcd8f7"
                _out.append(
                    f'<mark style="background:{_colour};padding:0 2px;'
                    f'border-radius:2px">{html.escape(_m.group(0))}</mark>'
                )
                _last = _m.end()
            _out.append(html.escape(text[_last:]))
            return "".join(_out)

        _paras = "".join(
            f'<p style="margin:0 0 0.9em">{_mark(_p)}</p>'
            for _p in _row.article_text.split("\n\n")
            if _p.strip()
        )

        _view = mo.vstack(
            [
                mo.md(
                    f"**{_row.date:%d %B %Y}** · issue {int(_row.issue_number)} · "
                    f"page `{_row.page_id}` · {int(_row.n_magic)} mention(s) of magic\n\n"
                    f"Scan: `{_row.raw_path}`"
                ),
                mo.Html(
                    '<div style="max-height:32em;overflow-y:auto;padding:1em 1.2em;'
                    'border:1px solid rgba(128,128,128,0.35);border-radius:6px;'
                    'line-height:1.55;text-align:justify">'
                    f"{_paras}</div>"
                ),
            ]
        )

    _view
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Everything, in one scroll

    The same articles stacked as an accordion, for reading straight through
    rather than clicking row by row. Collapsed by default; the concordance line
    is in each title.
    """)
    return


@app.cell
def _(html, mo, win):
    _panels = {}
    for _aid, _grp in win.groupby("article_id", sort=False):
        _r = _grp.iloc[0]
        _title = (
            f"{_r.date:%Y-%m-%d} · {_r.headline[:70]} "
            f"({int(_r.n_magic)} × magic, {int(_r.schism_terms)} schism terms)"
        )
        _panels[_title] = mo.Html(
            '<div style="line-height:1.55;text-align:justify">'
            + "".join(
                f'<p style="margin:0 0 0.9em">{html.escape(_p)}</p>'
                for _p in _r.article_text.split("\n\n")
                if _p.strip()
            )
            + "</div>"
        )

    mo.accordion(_panels) if _panels else mo.md("*Nothing in this window.*")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The cached table

    One row per mention. `article_text` is the whole article, repeated across
    its mentions, so a row is self-contained.
    """)
    return


@app.cell
def _(mentions):
    mentions
    return


if __name__ == "__main__":
    app.run()
