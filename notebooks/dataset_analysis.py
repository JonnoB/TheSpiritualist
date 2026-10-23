# Runs in the project venv, like notebooks/benchmark_spacer.py:
#
#     marimo edit notebooks/keyword_counts.py
#
# No PEP-723 header, so marimo will not offer to sandbox it. Everything it needs
# (pandas, seaborn, matplotlib) is in the project venv already.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Keyword counts by issue

    Counts a fixed set of keywords across the finished corpus, aggregated to the 416
    issues, which is the grain that supports both a total-per-keyword bar chart and a
    time series (each issue carries a publication date).

    Counts are reported two ways. **Raw counts** answer "how often does this word
    appear"; **rate per million words** answers "how prominent is it", and is the one
    to read across time, because issues vary in length.
    """)
    return


@app.cell
def _():
    import re
    import unicodedata
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    return Path, mo, pd, plt, re, sns, unicodedata


@app.cell
def _():
    """The keywords, as regular expressions.

    Each pattern is wrapped in word boundaries and matched case-insensitively, so
    only whole words count. Derived forms are deliberately *not* counted: matching
    `spirit` as a prefix would sweep in "spiritual", "spiritualism" and
    "spiritualist", and the masthead alone puts "The Spiritualist" on all 6,365
    pages. Plurals are included because they are the same word.

    Two spellings need care:

    * `seance` also appears as "séance". Accents are stripped during
      normalisation, so both forms match this one pattern.
    * `ouija` is matched together with the "oujia" transposition, which appears
      both in OCR output and in period print.
    """
    KEYWORDS = {
        "ghost": r"ghosts?",
        "spirit": r"spirits?",
        "demon": r"demons?",
        "sprite": r"sprites?",
        "magic": r"magic",
        "occult": r"occult",
        "supernatural": r"supernatural",
        "apparition": r"apparitions?",
        "seance": r"seances?",
        "rapping": r"rappings?",
        "ouija": r"(?:ouija|oujia)",
        "medium": r"mediums?",
        "psychic": r"psychics?",
    }

    # A region cannot hold more text than its pixels allow. Anything far above
    # this is a collapsed decode -- a loop or a counting sequence -- and one such
    # region can dominate a keyword's count on its own.
    CHARS_PER_MPX_MAX = 10_000
    return CHARS_PER_MPX_MAX, KEYWORDS


@app.cell
def _(Path, pd):
    """Load the finished corpus and join each region to its issue date."""
    ROOT = Path(__file__).resolve().parent.parent
    DATASET = ROOT / "data/production/final_dataset.parquet"
    DATES = ROOT / "data/issue_date_mapping.csv"
    OUT_DIR = ROOT / "data/production"
    FIG_DIR = ROOT / "data/figures"

    df = pd.read_parquet(
        DATASET,
        columns=["custom_id", "page_id", "issue_folder", "label", "crop_w", "crop_h", "text"],
    )

    # One date source for the whole notebook, keyed on the NLS folder reference.
    # This is the parsed form of the NLS inventory
    # (data/nls-data-spiritualistNewspaper/spiritualistNewspaper-inventory.csv),
    # built by scripts/build_issue_date_mapping_corrected.py from the METS
    # holdings records. Prefer it to the raw inventory: it carries the manual
    # correction for issue 238, which the NLS metadata dates March 23rd 1877 when
    # the issue is in fact March 16th.
    issue_dates = pd.read_csv(DATES, dtype={"folder": str})[
        ["folder", "standardised_date", "date_precision", "issue_number", "number_of_pages"]
    ]
    # Two of the 416 issues are dated to the month only ("1882-03"), so the dates
    # are mixed-precision ISO strings. Those two land on the 1st of their month,
    # which is within the plotting resolution of a fortnightly periodical.
    issue_dates["date"] = pd.to_datetime(issue_dates["standardised_date"], format="ISO8601")

    df = df.merge(
        issue_dates.rename(columns={"folder": "issue_folder"}), on="issue_folder", how="left"
    )
    assert df["date"].notna().all(), "some regions have no issue date"

    print(f"{len(df):,} regions, {df.issue_folder.nunique()} issues, "
          f"{df.page_id.nunique():,} pages")
    print(f"dates {df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d}")
    return FIG_DIR, OUT_DIR, df, issue_dates


@app.cell
def _(df):
    df
    return


@app.cell
def _(CHARS_PER_MPX_MAX, df):
    """Drop collapsed regions before counting anything."""
    _chars_per_mpx = df.text.str.len() / ((df.crop_w * df.crop_h) / 1e6)
    _bad = _chars_per_mpx > CHARS_PER_MPX_MAX

    clean = df[~_bad].reset_index(drop=True)

    print(f"dropped {int(_bad.sum())} collapsed region(s) "
          f"({df.loc[_bad, 'text'].str.len().sum():,} characters)")
    print(f"kept {len(clean):,} regions")
    return (clean,)


@app.cell
def _(clean, pd, re, unicodedata):
    """Normalise the text once, before any counting.

    Three things would otherwise distort the counts:

    * **HTML.** olmOCR renders tables as HTML, so tags sit inside the text and
      inside word boundaries.
    * **Hyphenation.** Newsprint breaks words at line ends, so "spirit-\\nual"
      would hide a match from a word-boundary search.
    * **Accents.** "séance" and "seance" are the same word; stripping accents
      lets one pattern match both.
    """

    def normalise(text: str) -> str:
        text = re.sub(r"<[^>]+>", " ", str(text))          # HTML tags
        text = re.sub(r"-\n(\w)", r"\1", text)             # hyphenated line breaks
        text = text.lower()
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if not unicodedata.combining(c))  # accents
        return re.sub(r"\s+", " ", text).strip()

    norm = clean.text.map(normalise)
    words = norm.str.split().str.len()

    counted = pd.DataFrame(
        {
            "issue_folder": clean.issue_folder,
            "date": clean.date,
            "issue_number": clean.issue_number,
            "text": norm,
            "n_chars": norm.str.len(),
            "n_words": words,
        }
    )

    print(f"total characters : {counted.n_chars.sum():,}")
    print(f"total words      : {counted.n_words.sum():,}")
    return (counted,)


@app.cell
def _(counted):
    counted
    return


@app.cell(hide_code=True)
def _(clean, counted, mo):
    mo.md(f"""
    ## Corpus totals

    | | |
    |---|---|
    | issues | {counted.issue_folder.nunique()} |
    | regions | {len(clean):,} |
    | characters | {counted.n_chars.sum():,} |
    | words | {counted.n_words.sum():,} |

    Counted after normalisation, so HTML markup is excluded and hyphenated words
    are joined back together.
    """)
    return


@app.cell
def _(FIG_DIR, clean, counted, mo):
    """The same totals as a booktabs LaTeX table, for the paper.

    Written to disk so the paper can \\input it rather than carry a copy that
    goes stale when the corpus is rebuilt.
    """
    _rows = [
        ("Issues", counted.issue_folder.nunique()),
        ("Pages", clean.page_id.nunique()),
        ("Regions", len(clean)),
        ("Characters", int(counted.n_chars.sum())),
        ("Words", int(counted.n_words.sum())),
    ]

    corpus_totals_tex = "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\begin{tabular}{lr}",
            r"\toprule",
            r"\textbf{Quantity} & \textbf{Count} \\",
            r"\midrule",
            *[f"{_name} & {_value:,} \\\\" for _name, _value in _rows],
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{The Spiritualist corpus as extracted. Characters and words "
            r"are counted after normalisation, so OCR markup is excluded and "
            r"words hyphenated across line breaks are rejoined.}",
            r"\label{tab:corpus_totals}",
            r"\end{table}",
        ]
    )

    _out = FIG_DIR / "corpus_totals.tex"
    _out.parent.mkdir(parents=True, exist_ok=True)
    _out.write_text(corpus_totals_tex + "\n")
    print(f"-> {_out}")

    mo.md(f"```latex\n{corpus_totals_tex}\n```")
    return


@app.cell
def _(KEYWORDS, OUT_DIR, counted, pd):
    """Count each keyword per region, then aggregate to issues."""
    _per_region = pd.DataFrame(
        {
            name: counted.text.str.count(rf"\b{pattern}\b")
            for name, pattern in KEYWORDS.items()
        }
    )
    _per_region["issue_folder"] = counted.issue_folder

    by_issue = (
        _per_region.groupby("issue_folder", as_index=False).sum()
        .merge(
            counted.groupby("issue_folder", as_index=False).agg(
                date=("date", "first"),
                issue_number=("issue_number", "first"),
                n_words=("n_words", "sum"),
                n_chars=("n_chars", "sum"),
            ),
            on="issue_folder",
        )
        .sort_values("date", ignore_index=True)
    )

    # Long form: one row per issue per keyword, which is what both plots want.
    counts_long = by_issue.melt(
        id_vars=["issue_folder", "date", "issue_number", "n_words", "n_chars"],
        value_vars=list(KEYWORDS),
        var_name="keyword",
        value_name="count",
    )
    counts_long["per_million_words"] = (
        1e6 * counts_long["count"] / counts_long["n_words"]
    )

    _out = OUT_DIR / "keyword_counts_by_issue.csv"
    counts_long.to_csv(_out, index=False)
    print(f"{len(counts_long):,} rows ({by_issue.issue_folder.nunique()} issues x "
          f"{len(KEYWORDS)} keywords) -> {_out}")
    return (counts_long,)


@app.cell(hide_code=True)
def _(counts_long, mo):
    """Totals per keyword across the whole corpus."""
    totals = (
        counts_long.groupby("keyword", as_index=False)
        .agg(count=("count", "sum"), issues_present=("count", lambda s: int((s > 0).sum())))
        .sort_values("count", ascending=False, ignore_index=True)
    )
    totals["per_million_words"] = (
        1e6 * totals["count"] / counts_long.groupby("issue_folder").n_words.first().sum()
    ).round(1)

    mo.vstack([mo.md("## Totals per keyword"), mo.ui.table(totals, selection=None)])
    return (totals,)


@app.cell
def _():
    50844/1624
    return


@app.cell
def _(FIG_DIR, plt, sns, totals):
    """Bar chart: total mentions per keyword."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _fig, _ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=totals, x="count", y="keyword", color="#4a6fa5", ax=_ax)
    _ax.set_xlabel("mentions in the corpus")
    _ax.set_ylabel("")
    _ax.set_title("Spooky words")
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "keyword_totals.pdf")
    _fig.savefig(FIG_DIR / "keyword_totals.png", dpi=200)
    _fig
    return


@app.cell
def _(FIG_DIR, counts_long, sns):
    """Time series: rate per million words, one panel per keyword.

    Rate rather than raw count, because issues differ in length; a panel per
    keyword rather than 13 lines on one axis, because the rates differ by two
    orders of magnitude and the small ones would be invisible.
    """
    _order = (
        counts_long.groupby("keyword")["count"].sum().sort_values(ascending=False).index.tolist()
    )

    _g = sns.relplot(
        data=counts_long,
        x="date",
        y="per_million_words",
        col="keyword",
        col_order=_order,
        col_wrap=4,
        kind="line",
        height=1.9,
        aspect=1.5,
        color="#4a6fa5",
        facet_kws={"sharey": False},
    )
    _g.set_titles("{col_name}")
    _g.set_axis_labels("", "per million words")
    for _ax in _g.axes.flat:
        _ax.tick_params(axis="x", rotation=45, labelsize=7)
    _g.figure.tight_layout()
    _g.figure.savefig(FIG_DIR / "keyword_timeseries.pdf")
    _g.figure.savefig(FIG_DIR / "keyword_timeseries.png", dpi=200)
    _g.figure
    return


@app.cell
def _(counts_long):
    counts_long
    return


@app.cell
def _(counts_long, mo, pd):
    """Keyword rates in the first half of the run against the second.

    Split by edition, not by date. The paper's cadence changes over its life, so
    cutting the calendar in half would put unequal numbers of issues either side;
    ranking the 416 editions by date and cutting at the midpoint gives 208 each
    way, which is what "first and second half of the editions" means.

    Rates are pooled within each half -- total mentions divided by total words --
    rather than averaged across issues. Averaging per-issue rates would let a
    short issue count as much as a long one, which is the same length bias the
    per-million normalisation exists to remove.
    """
    _issues = (
        counts_long[["issue_folder", "date", "n_words"]]
        .drop_duplicates("issue_folder")
        .sort_values("date", ignore_index=True)
    )
    _n = len(_issues)
    _issues["half"] = ["first"] * (_n // 2) + ["second"] * (_n - _n // 2)

    _agg = (
        counts_long.merge(_issues[["issue_folder", "half"]], on="issue_folder")
        .groupby(["keyword", "half"], as_index=False)
        .agg(count=("count", "sum"), words=("n_words", "sum"))
    )
    _agg["per_million"] = 1e6 * _agg["count"] / _agg["words"]

    halves = _agg.pivot(index="keyword", columns="half", values="per_million")
    halves["ratio"] = (halves["second"] / halves["first"]).replace(
        [float("inf"), -float("inf")], pd.NA
    )
    halves["change_pct"] = 100 * (halves["ratio"] - 1)
    halves = halves.round(1).sort_values("ratio", ascending=False).reset_index()
    halves.columns.name = None

    _bounds = _issues.groupby("half").agg(
        first_issue=("date", "min"), last_issue=("date", "max"), words=("n_words", "sum")
    )

    mo.vstack([
        mo.md(
            "## Rate per million words, first half vs second half of the editions\n\n"
            f"First half: {_bounds.loc['first', 'first_issue']:%b %Y} – "
            f"{_bounds.loc['first', 'last_issue']:%b %Y}, "
            f"{_bounds.loc['first', 'words']:,} words. "
            f"Second half: {_bounds.loc['second', 'first_issue']:%b %Y} – "
            f"{_bounds.loc['second', 'last_issue']:%b %Y}, "
            f"{_bounds.loc['second', 'words']:,} words.\n\n"
            "`ratio` is second half ÷ first half: above 1 the word gains ground, "
            "below 1 it loses it."
        ),
        mo.ui.table(halves, selection=None),
    ])
    return


@app.cell
def _():
    7.2/0.37
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Gender
    """)
    return


@app.cell
def _(FIG_DIR, issue_dates, pd, sns):
    """Issue-level gender counts, dated so they can be read as a time series.

    `issue_id` is the NLS folder reference -- the same key the corpus and the
    keyword counts use -- so the dates join straight on with no parsing.
    """
    gender_df = pd.read_parquet(
        'data/production/analysisdata/issue_gender-00000-of-00001.parquet'
    )

    gender_df['female_share'] = gender_df['female_mentions']/gender_df['name_mentions']

    gender_df = gender_df.merge(
        issue_dates.rename(columns={"folder": "issue_id"})[
            ["issue_id", "date", "issue_number", "date_precision"]
        ],
        on="issue_id",
        how="left",
    ).sort_values("date", ignore_index=True)

    _g =sns.lineplot(data=gender_df, y='female_share', x='date')
    _g.set(title='Gender balance of named persons over time',
           ylabel='fraction female of total mentioned',
           xlabel='date of publication')

    _g.figure.savefig(FIG_DIR / "gender_timeseries.pdf")
    _g.figure.savefig(FIG_DIR / "gender_timeseries.png", dpi=200)

    _g
    return (gender_df,)


@app.cell
def _(gender_df):
    gender_df['female_share'].mean()
    return


@app.cell
def _():
    48/(241+48)
    return


@app.cell
def _():
    21/(95+21)
    return


@app.cell
def _(pd):
    name_freq = pd.read_parquet('data/production/analysisdata/name_freq-00000-of-00001.parquet')
    return (name_freq,)


@app.cell
def _(name_freq):
    name_freq
    return


@app.cell
def _(name_freq):
    name_freq['title'].value_counts()
    return


@app.cell
def _():
    return


@app.cell
def _():
    (1308+458+327+76)/2703
    return


@app.cell
def _():
    (1308+458+327+76+ 5859+3206)/11768
    return


@app.cell
def _():
    (4852+1806+926)/11768
    return


@app.cell
def _(name_freq):
    gender_counts = name_freq['gender'].value_counts().reset_index()

    gender_counts['fract'] = gender_counts['count']/gender_counts['count'].sum()

    gender_counts
    return


@app.cell
def _():
    return


@app.cell
def _(name_freq):
    name_freq['title'].unique()
    return


@app.cell
def _(name_freq):
    name_freq.loc[name_freq['gender_source']=='none']
    return


@app.cell
def _(pd):
    names_df = pd.read_parquet('data/production/analysisdata/names-00000-of-00001.parquet')

    names_df
    return


if __name__ == "__main__":
    app.run()
