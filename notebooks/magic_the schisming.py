# Runs in the project venv, like notebooks/dataset_analysis.py:
#
#     marimo edit "notebooks/magic_the schisming.py"
#
# No PEP-723 header, so marimo will not offer to sandbox it. Everything it needs
# (pandas, seaborn, matplotlib, Pillow) is in the project venv already.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Why does *magic* rise after 1875?

    `dataset_analysis.py` counts keywords per issue and shows the rate of *magic*
    climbing several-fold from late 1875. This notebook explains the rise.

    Most of the increase is book adverts that ran
    every issue (Davis's *Magic Staff*, the chapter list of Gregory's *Animal
    Magnetism*, the Hadji's "magicians of Whitechapel"). Prose use of the word
    also rises, and most of that rise is text about the Theosophy controversy,
    which starts with the issue of 5 November 1875.

    The notebook runs in four parts: extraction, the time series, the
    decomposition behind the paper's two tables, and a browser for checking
    any article against the printed page.

    The corpus is regions, but an article is what you read, so regions
    are regrouped into articles: within a page, a `headline` region that does
    not follow another headline starts a new article, and the `text`, `list` and
    `table` regions after it in reading order are its body. Running heads
    (`header`) are dropped. Articles that continue across a page break come out
    as two articles — the corpus carries no continuation marker to join them on.
    Because that is a heuristic, the prose result is also checked at region and
    page level, which need no article boundaries.
    """)
    return


@app.cell
def _():
    import html
    import io
    import re
    import unicodedata
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import plotnine as p9
    from PIL import Image, ImageDraw

    return Image, ImageDraw, Path, html, io, mo, p9, pd, re, unicodedata


@app.cell
def _(Path):
    """Paths, and the switch that forces the extraction to run again."""
    ROOT = Path(__file__).resolve().parent.parent
    DATASET = ROOT / "data/production_240_frames/final_dataset.parquet"
    DATES = ROOT / "data/issue_date_mapping.csv"
    KEYWORD_COUNTS = ROOT / "data/production_240_frames/keyword_counts_by_issue.csv"
    REGIONS_CACHE = ROOT / "data/production_240_frames/magic_regions.parquet"
    MENTIONS_CACHE = ROOT / "data/production_240_frames/magic_mentions.parquet"
    FIG_DIR = ROOT / "data/figures"

    REBUILD = False
    return (
        DATASET,
        DATES,
        FIG_DIR,
        KEYWORD_COUNTS,
        MENTIONS_CACHE,
        REBUILD,
        REGIONS_CACHE,
        ROOT,
    )


@app.cell
def _(pd):
    """Every rule in the notebook. The caches hold none of them, so changing a
    rule here takes effect on the next run without a rebuild."""

    # Wider than the keyword notebook's `\bmagic\b`: "magical", "magician" and
    # "art magic" belong to the same argument. `strict` on each mention marks the
    # ones the keyword count would have seen.
    MAGIC = r"magic\w*"

    # Same guard as the keyword notebook: a region cannot hold more text than its
    # pixels allow, and one collapsed decode can dominate a count on its own.
    CHARS_PER_MPX_MAX = 15_625  # 10,000 at 300 DPI; crops are now 240 DPI, 0.64 of the pixels

    # Characters either side of a match in the concordance line.
    KWIC_WIDTH = 90

    # What makes text Theosophy-related. The one list: it drives the bins, the
    # tables and the highlighting. Art Magic (1876) is in deliberately -- edited by
    # Emma Hardinge Britten, a founding member of the Theosophical Society.
    THEOSOPHY_TERMS = {
        "olcott": r"olcott",
        "blavatsky": r"blavatsk\w*",
        "theosophy": r"theosoph\w*",
        "isis_unveiled": r"isis unveiled",
        "elementaries": r"elementaries|elementals?",
        "adepts": r"adepts?",
        "art_magic": r"art.?magic",
    }
    THEOSOPHY_LINK = r"\b(?:" + "|".join(THEOSOPHY_TERMS.values()) + r")\b"

    # Period vocabulary that is worth seeing while reading but does not decide a
    # bin. The Banner of Light is the other side of the dispute, and is quoted on
    # every subject besides.
    HIGHLIGHT_TERMS = {
        "banner_of_light": r"banner of light",
        "occult": r"occult\w*",
        "kabbalah": r"(?:kabbal|cabbal)\w*",
        "katie_king": r"katie king",
        "holmes": r"holmes",
    }

    # Adverts. Matched on the mention's own concordance line: phrases that only
    # occur in the adverts that ran week after week.
    ADVERT_IN_CONTEXT = (
        r"magic staff|magic crystal|magic mirror|egyptian\s+magic|insanity,?\s+magic"
        r"|magic,? divination|lucid subjects|magic of science|magicians of\s+white.?chapel"
        r"|therap\w*,? magic|alchemy,? magic"
    )
    # Matched on the whole article, for the advert blocks whose magic line is
    # mangled by OCR but whose surrounding text is not.
    ADVERT_IN_ARTICLE = r"gregory.*mesmeri|mesmeri.*gregory|white.?chapel.*hadji|hadji.*white.?chapel"
    # Regions only: a region with this many prices ("7s. 6d.") is a book list.
    # Articles do not get this test, which is the one known difference between
    # the article and region advert rules.
    PRICE = r"\d+s\.\s?\d*d?\."
    ADVERT_PRICES_MIN = 3

    # The issue that first names the Theosophical Society (page 137190999),
    # asserted against the whole corpus below. "after" starts with that issue.
    # 1882 has only two issues and is left out.
    FIRST_THEOSOPHY_ISSUE = pd.Timestamp("1875-11-05")
    PERIODS = {
        "before": (pd.Timestamp("1869-01-01"), FIRST_THEOSOPHY_ISSUE - pd.Timedelta(days=1)),
        "after": (FIRST_THEOSOPHY_ISSUE, pd.Timestamp("1880-12-31")),
    }
    return (
        ADVERT_IN_ARTICLE,
        ADVERT_IN_CONTEXT,
        ADVERT_PRICES_MIN,
        CHARS_PER_MPX_MAX,
        FIRST_THEOSOPHY_ISSUE,
        HIGHLIGHT_TERMS,
        KWIC_WIDTH,
        MAGIC,
        PERIODS,
        PRICE,
        THEOSOPHY_LINK,
        THEOSOPHY_TERMS,
    )


@app.cell
def _(CHARS_PER_MPX_MAX, KWIC_WIDTH, MAGIC, re, unicodedata):
    """The extraction, as functions so the cache cell can skip them."""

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

    def load_regions(pd, dataset, dates_csv):
        """Every region, dated, collapse-guarded, in reading order, as prose."""
        df = pd.read_parquet(
            dataset,
            columns=[
                "page_id", "issue_folder", "raw_path", "label", "read_order",
                "bx", "by", "bw", "bh", "crop_w", "crop_h", "text",
            ],
        )

        # Same date source as every other notebook: the parsed NLS inventory,
        # which carries the manual correction for issue 238.
        issue_dates = pd.read_csv(dates_csv, dtype={"folder": str})[
            ["folder", "standardised_date", "issue_number"]
        ]
        issue_dates["date"] = pd.to_datetime(
            issue_dates["standardised_date"], format="ISO8601"
        )
        df = df.merge(
            issue_dates.drop(columns="standardised_date").rename(columns={"folder": "issue_folder"}),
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
        df = df.sort_values(["issue_folder", "page_id", "read_order"], ignore_index=True)
        df["prose"] = df.text.map(readable)
        return df.drop(columns=["text", "crop_w", "crop_h"])

    def build_magic_mentions(pd, regions):
        """One row per mention of magic, each carrying its whole article."""
        df = regions

        # An article starts at a headline that does not follow another headline,
        # so a title and its standfirst stay together instead of splitting.
        _is_head = df.label.eq("headline")
        _starts = _is_head & ~_is_head.groupby(df.page_id).shift(fill_value=False)
        df = df.assign(
            article_id=df.page_id
            + "-"
            + _starts.groupby(df.page_id).cumsum().astype(str).str.zfill(2)
        )

        body = df[~df.label.isin(["headline", "header", "image"])]
        articles = body.groupby("article_id", as_index=False).agg(
            issue_folder=("issue_folder", "first"),
            issue_number=("issue_number", "first"),
            date=("date", "first"),
            page_id=("page_id", "first"),
            raw_path=("raw_path", "first"),
            read_order=("read_order", "first"),
            n_regions=("prose", "size"),
            body=("prose", lambda s: "\n\n".join(s)),
        )
        headlines = (
            df[_is_head].groupby("article_id")["prose"].apply(" — ".join).rename("headline")
        )
        articles = articles.merge(headlines, on="article_id", how="left")
        articles["headline"] = articles["headline"].fillna("[no headline]")
        articles["article_text"] = articles.headline + "\n\n" + articles.body
        print(f"{len(articles):,} articles across {articles.issue_folder.nunique()} issues")

        hits = articles[articles.article_text.str.contains(MAGIC, case=False, regex=True)].copy()
        hits["n_magic"] = hits.article_text.str.count(rf"(?i)\b{MAGIC}\b")
        hits = hits[hits.n_magic > 0].reset_index(drop=True)
        print(f"{len(hits):,} articles mention magic ({int(hits.n_magic.sum()):,} mentions)")

        # One row per mention, carrying its article with it. The article text is
        # repeated across an article's mentions; parquet's dictionary encoding
        # absorbs that, and it keeps the cache to a single self-contained table.
        _pattern = re.compile(rf"\b{MAGIC}\b", re.I)
        rows = []
        for _art in hits.itertuples():
            for _m in _pattern.finditer(_art.article_text):
                _s, _e = _m.span()
                rows.append(
                    {
                        "article_id": _art.article_id,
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

    return build_magic_mentions, load_regions


@app.cell
def _(
    DATASET,
    DATES,
    MENTIONS_CACHE,
    REBUILD,
    REGIONS_CACHE,
    build_magic_mentions,
    load_regions,
    pd,
):
    """Load both caches, or build them once and write them.

    Both are rule-free: the regions as prose, and the mentions with their
    articles. Bins and flags are computed from them on every run.
    """
    if REGIONS_CACHE.exists() and MENTIONS_CACHE.exists() and not REBUILD:
        regions = pd.read_parquet(REGIONS_CACHE)
        mentions = pd.read_parquet(MENTIONS_CACHE)
        print(f"loaded {len(regions):,} regions and {len(mentions):,} mentions")
    else:
        regions = load_regions(pd, DATASET, DATES)
        mentions = build_magic_mentions(pd, regions)
        REGIONS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        regions.to_parquet(REGIONS_CACHE, index=False)
        mentions.to_parquet(MENTIONS_CACHE, index=False)
        print(f"wrote {len(regions):,} regions and {len(mentions):,} mentions")

    print(
        f"{mentions.article_id.nunique():,} articles, "
        f"{mentions.date.min():%Y-%m-%d} to {mentions.date.max():%Y-%m-%d}, "
        f"{int(mentions.strict.sum()):,} of {len(mentions):,} are the bare word"
    )
    return mentions, regions


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Where the mentions are
    """)
    return


@app.cell
def _(FIG_DIR, FIRST_THEOSOPHY_ISSUE, KEYWORD_COUNTS, p9, pd):
    """Magic across the whole run, with the split at the first Theosophy issue.

    Rate per million words, because issues differ in length; it is the series the
    keyword notebook plots (the bare word only), drawn large enough to place the
    split on a calendar.
    """
    _series = pd.read_csv(KEYWORD_COUNTS, parse_dates=["date"])
    _series = _series[_series.keyword == "magic"].sort_values("date")
    # The midpoint of the publications: the median issue date, so half the issues
    # fall either side. Not the calendar midpoint, since frequency rose over the run.
    _midpoint = _series.date.median()
    # Headroom above the tallest spike, so the labels sit clear of the series.
    _top = 1.3 * _series.per_million_words.max()

    magic_timeseries_plot = (
        p9.ggplot(_series, p9.aes("date", "per_million_words"))
        + p9.geom_vline(xintercept=FIRST_THEOSOPHY_ISSUE, colour="#8a6320", linetype="dashed")
        + p9.geom_vline(xintercept=_midpoint, colour="#8a6320", linetype="dashed")
        + p9.annotate(
            "text",
            # Just right of the line, above the series.
            x=_midpoint + pd.Timedelta(days=40),
            y=_top,
            label=f"Midpoint of the run\n{len(_series) // 2} issues either side",
            ha="left",
            va="top",
            size=12,
            colour= "#8a6320",#"#555555",
        )
        + p9.geom_line(colour="#4a6fa5", size=0.8)
        + p9.annotate(
            "text",
            # Just left of the line, above the series.
            x=FIRST_THEOSOPHY_ISSUE - pd.Timedelta(days=40),
            y=_top,
            label=f"First mention of Theosophy\n{FIRST_THEOSOPHY_ISSUE:%-d %B %Y}",
            ha="right",
            va="top",
            size=12,
            colour="#8a6320",
        )
        + p9.scale_x_datetime(date_labels="%Y")
        + p9.scale_y_continuous(limits=(0, _top))
        + p9.labs(
            title="“Magic” across the run of The Spiritualist",
            x="",
            y="mentions per million words",
        )
        + p9.theme_bw()
        + p9.theme(figure_size=(9, 3.4))
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    magic_timeseries_plot.save(FIG_DIR / "magic_timeseries.png", dpi=300, verbose=False)
    magic_timeseries_plot.draw()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What the rise is made of

    The run is split at the issue that first names the Theosophical Society
    (1875-11-05, page 137190999): *before* is every issue up to it, *after* is
    that issue onwards. Every mention of magic is put in one of three bins:

    * **advert** — one of the adverts that put magic in the paper week after
      week: the Davis list (*Magic Staff*), the chapter list of Gregory's
      *Animal Magnetism* (magic crystal, magic mirror, Egyptian magic …), the
      press notices for the Hadji's "magicians of Whitechapel", and the rare-books
      small ad;
    * **theosophy** — prose in an article that also names any of
      `THEOSOPHY_TERMS`: Olcott, Blavatsky, theosophy, *Isis Unveiled*,
      elementaries, adepts or *Art Magic*;
    * **other** — the rest of the prose.

    The question is how much of the change in the rate of magic each bin
    accounts for. The bins are keyword rules, so the split is approximate.
    """)
    return


@app.cell
def _(
    ADVERT_IN_ARTICLE,
    ADVERT_IN_CONTEXT,
    KEYWORD_COUNTS,
    PERIODS,
    THEOSOPHY_LINK,
    mentions,
    pd,
):
    """Every mention in one bin, and the words each period has to divide by."""
    _ctx = (
        (mentions.before + " " + mentions.match + " " + mentions.after)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )
    _art = mentions.article_text.str.lower().str.replace("\n", " ")

    sources = mentions[["article_id", "page_id", "date"]].copy()
    sources["source"] = "other"
    sources.loc[_art.str.contains(THEOSOPHY_LINK), "source"] = "theosophy"
    sources.loc[
        _ctx.str.contains(ADVERT_IN_CONTEXT) | _art.str.contains(ADVERT_IN_ARTICLE),
        "source",
    ] = "advert"

    # Words per period, over the whole issue (adverts included), from the same
    # per-issue table the time series uses. Every keyword row carries the issue's
    # word count, so one keyword's rows are enough.
    _words = pd.read_csv(KEYWORD_COUNTS, parse_dates=["date"])
    _words = _words[_words.keyword == "magic"]
    period_words = {
        _p: _words[_words.date.between(*_r)].n_words.sum() for _p, _r in PERIODS.items()
    }

    def per_period(units):
        """Rate per million words of each bin in each period, from a frame with
        `date` and `source`; one row per unit, however the unit is defined."""
        return pd.DataFrame(
            {
                _p: units[units.date.between(*_r)].source.value_counts()
                / period_words[_p]
                * 1e6
                for _p, _r in PERIODS.items()
            }
        ).fillna(0)

    return per_period, sources


@app.cell
def _(mo, per_period, sources):
    """Mentions: how much of the change each bin accounts for."""
    _t = per_period(sources).reindex(["advert", "theosophy", "other"])
    _t.loc["total"] = _t.sum()
    _t["increase"] = _t.after - _t.before
    # Each bin's increase over the total increase, so the bins sum to 1.
    _t["share of total increase"] = _t.increase / _t.loc["total", "increase"]
    decomposition = _t

    _prose = _t.loc[["theosophy", "other"]].sum()
    mo.vstack(
        [
            mo.md(
                "### Mentions per million words\n\n"
                f"Magic goes from {_t.loc['total', 'before']:.0f} to "
                f"{_t.loc['total', 'after']:.0f} per million words. In prose "
                f"alone it goes from {_prose.before:.0f} to {_prose.after:.0f} "
                f"({_prose.after / _prose.before:.1f}×), and theosophy accounts for "
                f"{_t.loc['theosophy', 'increase'] / _prose.increase:.0%} of that rise.\n\n"
                "*share of total increase* is a bin's increase divided by the "
                "increase of the total, so the three bins sum to 1."
            ),
            mo.ui.table(
                _t.round({"before": 1, "after": 1, "increase": 1, "share of total increase": 2})
                .reset_index(names="source"),
                selection=None,
            ),
        ]
    )
    return (decomposition,)


@app.cell
def _():
    302/42
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does it depend on what an article is?

    The theosophy bin is a co-occurrence inside an article, and the articles
    are a heuristic. So the prose comparison is repeated on two units that need
    no article boundaries at all:

    * **region** — one layout block, usually a paragraph. Smaller than an
      article, so it misses magic and Olcott in different paragraphs of the same
      piece: a lower bound on theosophy.
    * **page** — all the prose regions on a page pooled. Larger than an
      article, so it joins unrelated pieces that share a page: an upper bound.

    A region is an advert if it carries one of the advert phrases or
    `ADVERT_PRICES_MIN` or more prices (`7s. 6d.`); the price test is cruder than
    the article rule, so some advert lists leak into region-level "other".
    """)
    return


@app.cell
def _(
    ADVERT_IN_ARTICLE,
    ADVERT_IN_CONTEXT,
    ADVERT_PRICES_MIN,
    FIRST_THEOSOPHY_ISSUE,
    MAGIC,
    PRICE,
    THEOSOPHY_LINK,
    regions,
):
    """Region-level flags: magic count, advert, theosophy."""
    _df = regions[~regions.label.isin(["header", "image"])]
    _low = _df.prose.str.lower()

    # 137084026_011 (1875-04-30) is a misread: the box crop cuts the line in half, and
    # the print says "Dialectical Society". Greedy OCR made it "Theosophical".
    _first = _df.date[
        _low.str.contains(r"theosophical\s+society")
        & ~_low.str.contains(r"sub-committees of the theosophical society")
    ].min()
    assert _first == FIRST_THEOSOPHY_ISSUE, f"first Theosophical Society mention is {_first:%Y-%m-%d}"

    flagged = _df.assign(
        n_magic=_low.str.count(rf"\b{MAGIC}\b"),
        region_advert=(
            _low.str.contains(ADVERT_IN_CONTEXT)
            | _low.str.contains(ADVERT_IN_ARTICLE)
            | (_low.str.count(PRICE) >= ADVERT_PRICES_MIN)
        ),
        theosophy=_low.str.contains(THEOSOPHY_LINK),
    )
    prose_regions = flagged[~flagged.region_advert][["page_id", "date", "n_magic", "theosophy"]]
    # Every region that says magic, advert or not, with its box for the browser.
    magic_regions = flagged[flagged.n_magic > 0]
    print(f"{(prose_regions.n_magic > 0).sum():,} prose regions say magic")
    return magic_regions, prose_regions


@app.cell
def _(mo, pd, per_period, prose_regions, sources):
    """The prose comparison at four units: mentions, then units smallest to largest."""

    def _binned(units):
        return units.assign(source=units.theosophy.map({True: "theosophy", False: "other"}))

    _prose = sources[sources.source != "advert"]
    _units = {
        "mention": _prose,
        "region": _binned(prose_regions[prose_regions.n_magic > 0]),
        "article": _prose.groupby("article_id", as_index=False).agg(
            date=("date", "first"),
            source=("source", lambda s: "theosophy" if s.eq("theosophy").any() else "other"),
        ),
        "page": _binned(
            prose_regions.groupby("page_id", as_index=False)
            .agg(date=("date", "first"), n_magic=("n_magic", "sum"), theosophy=("theosophy", "max"))
            .query("n_magic > 0")
        ),
    }

    _rows = []
    for _name, _u in _units.items():
        _t = per_period(_u).reindex(["theosophy", "other"]).fillna(0)
        _all = _t.sum()
        _rows.append(
            {
                "unit": _name,
                "prose before": _all.before,
                "prose after": _all.after,
                "theosophy before": _t.loc["theosophy", "before"],
                "theosophy after": _t.loc["theosophy", "after"],
                "theosophy share after": _t.loc["theosophy", "after"] / _all.after,
                # As in the mentions table, but over the prose increase only.
                "theosophy share of prose increase": (
                    _t.loc["theosophy", "after"] - _t.loc["theosophy", "before"]
                )
                / (_all.after - _all.before),
            }
        )
    unit_comparison = pd.DataFrame(_rows)

    mo.vstack(
        [
            mo.md(
                "Units per million words. Mentions count every occurrence; the "
                "other three count each unit once, however often it says magic."
            ),
            mo.ui.table(unit_comparison.round(2), selection=None),
        ]
    )
    return (unit_comparison,)


@app.cell
def _(PERIODS, decomposition, mo, unit_comparison):
    """Both tables as LaTeX (booktabs), to copy into the paper."""
    _before = f"issues to {PERIODS['before'][1]:%-d %b %Y}"
    _after = f"{PERIODS['after'][0]:%-d %b %Y}--{PERIODS['after'][1]:%-d %b %Y}"

    _names = {
        "advert": "Adverts",
        "theosophy": "Prose: Theosophy",
        "other": "Prose: other",
        "total": "Total",
    }
    _body = []
    for _src, _r in decomposition.iterrows():
        if _src == "total":
            _body.append(r"\midrule")
        _body.append(
            f"{_names[_src]} & {_r.before:.1f} & {_r.after:.1f} & {_r.increase:.1f} "
            rf"& {100 * _r['share of total increase']:.1f}\% \\"
        )
    _sources_tex = "\n".join(
        [
            r"\begin{table}[ht]",
            r"\centering",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Source & Before & After & Increase & Share of increase \\",
            r"\midrule",
            *_body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Mentions of ``magic'' per million words, before ("
            + _before
            + r") and after ("
            + _after
            + r") the first issue to name the Theosophical Society. "
            r"\emph{Share of increase} is each source's increase divided by the total increase. "
            r"Prose is Theosophy-related when the article also names Olcott, Blavatsky, "
            r"theosophy, \emph{Isis Unveiled}, elementaries, adepts or \emph{Art Magic} (1876), "
            r"edited by Theosophical Society founding member Emma Hardinge Britten.}",
            r"\label{tab:magic_sources}",
            r"\end{table}",
        ]
    )

    _rows = []
    for _, _r in unit_comparison.iterrows():
        _rows.append(
            f"{_r.unit.capitalize()} & {_r['prose before']:.1f} & {_r['prose after']:.1f} "
            f"& {_r['theosophy before']:.1f} & {_r['theosophy after']:.1f} "
            rf"& {100 * _r['theosophy share after']:.1f}\% "
            rf"& {100 * _r['theosophy share of prose increase']:.1f}\% \\"
        )
        # Mentions count occurrences, the rest count units: rule them apart.
        if _r.unit == "mention":
            _rows.append(r"\midrule")
    _units_tex = "\n".join(
        [
            r"\begin{table}[ht]",
            r"\centering",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r" & \multicolumn{2}{c}{All prose} & \multicolumn{2}{c}{Theosophy} "
            r"& \multicolumn{2}{c}{Theosophy share} \\",
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
            r"Unit & Before & After & Before & After & Of prose after & Of increase \\",
            r"\midrule",
            *_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Prose mentioning ``magic'', adverts removed, in units per million words. "
            r"Mentions count every occurrence; the other three count each unit once, "
            r"however often it says magic. Regions (a lower bound) and pages (an upper bound) "
            r"need no article segmentation. Theosophy terms as in "
            r"Table~\ref{tab:magic_sources}, matched within the unit.}",
            r"\label{tab:magic_units}",
            r"\end{table}",
        ]
    )

    mo.md(f"### LaTeX\n\n```latex\n{_sources_tex}\n```\n\n```latex\n{_units_tex}\n```")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checking an article against the page

    One row per article that says magic. Use the table's own filters to narrow
    it — by `bins`, date, headline. Pick a row to read the article with magic
    (yellow), the Theosophy terms (blue) and the supporting vocabulary (grey)
    marked, next to the page with its magic regions boxed and cropped from the
    scan. *region rule* is how the region-level advert test reads each crop.

    Some pages' layout boxes sit slightly left of the printed column, clipping
    line ends; the margin widens each crop so that shows.
    """)
    return


@app.cell
def _(THEOSOPHY_LINK, mentions, mo, sources):
    _m = mentions.assign(source=sources.source)
    _arts = (
        _m.groupby("article_id", as_index=False, sort=False)
        .agg(
            date=("date", "first"),
            bins=("source", lambda s: ", ".join(sorted(set(s)))),
            headline=("headline", "first"),
            n_magic=("match", "size"),
            kwic=("kwic", "first"),
            article_text=("article_text", "first"),
            page_id=("page_id", "first"),
        )
        .sort_values(["date", "page_id"], ignore_index=True)
    )
    _arts["theosophy_terms"] = _arts.article_text.str.lower().str.count(THEOSOPHY_LINK)
    article_table = mo.ui.table(
        _arts.drop(columns="article_text").assign(
            date=_arts.date.dt.strftime("%Y-%m-%d"), headline=_arts.headline.str.slice(0, 60)
        ),
        selection="single",
        page_size=15,
        initial_selection=[0] if len(_arts) else None,
        wrapped_columns=["kwic"],
    )
    crop_margin = mo.ui.slider(0, 5, step=0.5, value=1, label="crop margin (% of page width)")
    mo.vstack([article_table, crop_margin])
    return article_table, crop_margin


@app.cell
def _(
    HIGHLIGHT_TERMS,
    Image,
    ImageDraw,
    MAGIC,
    ROOT,
    THEOSOPHY_TERMS,
    article_table,
    crop_margin,
    html,
    io,
    magic_regions,
    mentions,
    mo,
    re,
):
    """The selected article as text, and on its page."""

    def _png(img):
        _buf = io.BytesIO()
        img.save(_buf, format="PNG")
        return _buf.getvalue()

    # Theosophy first, so "Art Magic" is marked as the book, not as the word.
    _marker = re.compile(
        r"(?P<theosophy>\b(?:" + "|".join(THEOSOPHY_TERMS.values()) + r")\b)"
        rf"|(?P<magic>\b{MAGIC}\b)"
        r"|(?P<supporting>\b(?:" + "|".join(HIGHLIGHT_TERMS.values()) + r")\b)",
        re.I,
    )
    _colours = {"magic": "#f7d060", "theosophy": "#bcd8f7", "supporting": "#d9d9d9"}

    def _mark(text: str) -> str:
        _out, _last = [], 0
        for _m in _marker.finditer(text):
            _out.append(html.escape(text[_last:_m.start()]))
            _out.append(
                f'<mark style="background:{_colours[_m.lastgroup]};padding:0 2px;'
                f'border-radius:2px;color:#111">{html.escape(_m.group(0))}</mark>'
            )
            _last = _m.end()
        _out.append(html.escape(text[_last:]))
        return "".join(_out)

    _sel = article_table.value
    if _sel is None or len(_sel) == 0:
        _view = mo.md("*Select an article above.*")
    else:
        _art = mentions[mentions.article_id == _sel["article_id"].iloc[0]].iloc[0]
        _text = _art.article_text
        _on_page = magic_regions[magic_regions.page_id == _art.page_id]
        # A region's prose appears verbatim inside its article's text.
        _regs = _on_page[_on_page.prose.map(lambda _p: _p in _text)].sort_values("read_order")
        _note = ""
        if _regs.empty:
            _regs = _on_page.sort_values("read_order")
            _note = " · no region matched the article text, showing every magic region on the page"

        _page = Image.open(ROOT / _art.raw_path).convert("RGB")
        _w, _h = _page.size
        _boxes = [
            (_r.bx * _w, _r.by * _h, (_r.bx + _r.bw) * _w, (_r.by + _r.bh) * _h)
            for _r in _regs.itertuples()
        ]

        _thumb = _page.copy()
        _draw = ImageDraw.Draw(_thumb)
        for _b in _boxes:
            _draw.rectangle(_b, outline=(214, 48, 49), width=10)
        _thumb.thumbnail((420, 640))

        _pad = crop_margin.value / 100 * _w
        _crops = []
        for _r, (_x0, _y0, _x1, _y1) in zip(_regs.head(6).itertuples(), _boxes):
            _c = _page.crop(
                (
                    round(max(0, _x0 - _pad)),
                    round(max(0, _y0 - _pad)),
                    round(min(_w, _x1 + _pad)),
                    round(min(_h, _y1 + _pad)),
                )
            )
            _crops.append(
                mo.vstack(
                    [
                        mo.md(
                            f"`{_r.label}` · read order {_r.read_order} · region rule: "
                            f"{'advert' if _r.region_advert else 'prose'}"
                        ),
                        mo.image(_png(_c), width=min(_c.width, 520)),
                    ]
                )
            )
        if len(_regs) > 6:
            _crops.append(mo.md(f"*…and {len(_regs) - 6} more region(s)*"))

        _paras = "".join(
            f'<p style="margin:0 0 0.9em">{_mark(_p)}</p>'
            for _p in _text.split("\n\n")
            if _p.strip()
        )
        _view = mo.vstack(
            [
                mo.md(
                    f"**{_art.date:%d %B %Y}** · issue {int(_art.issue_number)} · page "
                    f"`{_art.page_id}` · {int(_art.n_magic)} mention(s) · "
                    f"{len(_regs)} region(s){_note}\n\nScan: `{_art.raw_path}`"
                ),
                mo.hstack(
                    [
                        mo.Html(
                            '<div style="max-height:48em;overflow-y:auto;padding:1em 1.2em;'
                            "border:1px solid rgba(128,128,128,0.35);border-radius:6px;"
                            'line-height:1.55;text-align:justify">'
                            f"{_paras}</div>"
                        ),
                        mo.vstack([mo.image(_png(_thumb)), *_crops]),
                    ],
                    widths=[1, 1],
                    align="start",
                ),
            ]
        )
    _view
    return


if __name__ == "__main__":
    app.run()
