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
    import re
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    ROOT = Path(__file__).resolve().parent.parent
    DATA = ROOT / "data" / "production_240_frames"

    dataset = pd.read_parquet(
        DATA / "final_dataset.parquet",
        columns=["custom_id", "page_id", "issue_folder", "label", "crop_path",
                 "raw_path", "text", "disagreement", "repaired", "page_disagreement"],
    )
    dataset = dataset[dataset.text.notna() & (dataset.label != "image")].reset_index(drop=True)
    # Join hyphenated line breaks and flatten newlines so phrases split
    # across lines still match.
    dataset["flat"] = (
        dataset.text.str.replace(r"-\n", "", regex=True).str.replace(r"\s*\n\s*", " ", regex=True)
    )
    dates = pd.read_csv(ROOT / "data" / "issue_date_mapping.csv", dtype={"folder": str})
    dataset["date"] = dataset.issue_folder.map(dict(zip(dates.folder, dates.standardised_date)))
    return ROOT, dataset, html, mo, pd, re


@app.cell
def _(mo):
    mo.md(r"""
    # Opening quote search

    Looking for a line from *The Spiritualist* to open the paper. It should
    touch on either **expectation shaping perception** (ideomotor, Carpenter's
    "expectant attention", unconscious cerebration, hallucination) or
    **establishing truth without ground truth** (test conditions, independent
    witnesses).

    Each hit shows the sentence it falls in, plus one sentence either side.
    `disagreement` is the region's resample disagreement, so a low value means
    a more trustworthy reading. Check any candidate against the crop before
    quoting it.
    """)
    return


@app.cell
def _():
    TERMS = {
        "ideomotor": r"ideo-?\s?motor",
        "expectant attention": r"expectant\s+attention",
        "unconscious cerebration": r"unconscious\s+cerebration",
        "unconscious muscular": r"unconscious\s+muscular",
        "Carpenter": r"\bCarpenter\b",
        "Faraday": r"\bFaraday\b",
        "hallucination": r"hallucinat\w*",
        "delusion": r"\bdelusions?\b",
        "imagination": r"\bimagination\b",
        "expectation": r"\bexpectations?\b",
        "self-deception": r"self-?\s?decepti\w*",
        "prepossession": r"prepossess\w*|preconceiv\w*",
        "test conditions": r"test\s+conditions",
        "independent witnesses": r"independent\s+(?:witness|testimony|observ)\w*",
        "planchette": r"planchette\w*",
        "automatic writing": r"automatic\s+writing",
    }
    return (TERMS,)


@app.cell
def _(TERMS, dataset, mo):
    terms = mo.ui.multiselect(list(TERMS), value=["prepossession", "ideomotor", "expectant attention"], label="terms")
    # Default finds the chosen opening quote: Serjeant Cox, 9 Nov 1877, p. 225.
    custom = mo.ui.text(value=r"find\s+something\s+they\s+hoped\s+to\s+find", label="extra regex (optional)", full_width=True)
    labels = mo.ui.multiselect(
        sorted(dataset.label.unique()), value=["text", "list"], label="region labels"
    )
    max_dis = mo.ui.slider(0.0, 1.0, step=0.01, value=0.2, label="max region disagreement", show_value=True)
    mo.vstack([mo.hstack([terms, labels]), custom, max_dis])
    return custom, labels, max_dis, terms


@app.cell
def _(TERMS, custom, dataset, labels, max_dis, pd, re, terms):
    SENT_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’]))\s+(?=[\"'“‘(]?[A-Z])")

    def context(flat, start, end):
        """The sentence containing the match, with one sentence either side."""
        sents, pos = [], 0
        for s in SENT_SPLIT.split(flat):
            i = flat.find(s, pos)
            sents.append((i, i + len(s)))
            pos = i + len(s)
        hit = next((k for k, (a, b) in enumerate(sents) if a <= start < b), 0)
        lo, hi = max(0, hit - 1), min(len(sents), hit + 2)
        return flat[sents[lo][0]:sents[hi - 1][1]]

    patterns = {t: TERMS[t] for t in terms.value}
    if custom.value.strip():
        patterns["custom"] = custom.value.strip()

    pool = dataset[dataset.label.isin(labels.value) & (dataset.disagreement <= max_dis.value)]
    rows = []
    for term, pat in patterns.items():
        rx = re.compile(pat, re.IGNORECASE)
        for r in pool[pool.flat.str.contains(pat, case=False, regex=True)].itertuples():
            for m in rx.finditer(r.flat):
                rows.append({
                    "term": term,
                    "date": r.date,
                    "custom_id": r.custom_id,
                    "disagreement": round(r.disagreement, 4),
                    "context": context(r.flat, m.start(), m.end()),
                })
    hits = (
        pd.DataFrame(rows, columns=["term", "date", "custom_id", "disagreement", "context"])
        .drop_duplicates(["custom_id", "context"])
        .sort_values(["term", "date"])
        .reset_index(drop=True)
    )
    return (hits,)


@app.cell
def _(hits, mo):
    table = mo.ui.table(
        hits,
        selection="multi",
        page_size=15,
        wrapped_columns=["context"],
        label=f"{len(hits)} hits — select rows to check against the scan",
    )
    table
    return (table,)


@app.cell
def _(ROOT, dataset, html, mo, table):
    def card(cid):
        r = dataset.set_index("custom_id").loc[cid]
        head = (
            f"**{cid}** · {r.label} · {r.date} · page {r.page_id} · "
            f"disagreement {r.disagreement:.4f} · page disagreement {r.page_disagreement:.4f}"
            + (" · repaired" if r.repaired else "")
        )
        return mo.vstack([
            mo.md(head),
            mo.hstack([
                mo.image(src=str(ROOT / r.crop_path)),
                mo.Html(f"<pre style='white-space: pre-wrap'>{html.escape(r.text)}</pre>"),
            ], widths=[1, 1], align="start"),
        ])

    picked = table.value.custom_id.unique() if len(table.value) else []
    mo.vstack([card(c) for c in picked], gap=2) if len(picked) else mo.md("_Select rows above to see the region beside its scan._")
    return


if __name__ == "__main__":
    app.run()
