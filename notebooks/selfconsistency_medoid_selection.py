# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "numpy",
#     "matplotlib",
#     "tqdm",
#     "mote_error",
# ]
#
# [tool.uv.sources]
# mote_error = { path = "/home/jbantu/mote_error", editable = true }
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import re
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from mote_error.ocr import spacer, text_to_counter

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    # The repetition feature, the raw-batch reader and the scoring normalisation
    # are imported, not reimplemented, so this notebook scores outputs exactly
    # as the pipeline and every other analysis does.
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
    from build_results import load_results
    from features import gt_free_feats
    from normalise import NORMALISATION, normalise

    return (
        NORMALISATION,
        PROJECT_ROOT,
        Path,
        gt_free_feats,
        load_results,
        normalise,
        mo,
        np,
        pd,
        plt,
        re,
        spacer,
        text_to_counter,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Repetition loops, resampling and the medoid, across OCR models

    Autoregressive OCR models occasionally collapse into a repetition loop. This
    notebook asks three questions of every model, scored on the ground-truth
    paragraph crops (`data/gt_paragraphs`, built by
    `scripts/experiments/dpi/build_gt_paragraphs.py`), whose reference text is
    exact, so the error measured is OCR error alone:

    1. **Detection.** How well does a ground-truth-free rule (trigram repetition
       above τ, optionally the token cap) find loops?
    2. **Repair.** If only the flagged crops are resampled, and the medoid of k
       samples is kept, how far do catastrophic outputs fall, and for how many
       extra OCR calls?
    3. **Temperature.** With the medoid choosing among samples, what does the
       sampling temperature do to the mean and the median error?

    The **medoid** is the sample with the lowest summed SpACER to the other k−1
    samples (both directions, since SpACER normalises by its reference). It needs
    no ground truth.

    Tesseract is the deterministic baseline: it does not decode autoregressively,
    so it cannot loop and has no temperature. It appears as a greedy-only model.

    **Definitions** (ground truth is used only to *score*, never to select):

    - *catastrophic*: SpACER > 0.5.
    - *loop*: a catastrophic output hand-labelled as a repetition loop, from
      `data/sc_labels/loop_labels.csv`. Labels are made by reading the output, not
      from the repetition score, so detection is not scored against itself.
      Unlabelled catastrophic outputs fall back to a length proxy (≥ 1.5× the
      ground truth's length), which also catches non-loops such as table-of-contents
      dot leaders and crops that bleed into the next article. Treat recall as
      provisional until every catastrophic first-pass output is labelled.
    - *error share*: the fraction of a model's total SpACER that sits in flagged
      outputs. It needs no loop definition, so it is the detection measure in the
      figure.
    - *first pass*: the greedy (T=0) output. Tesseract's only output is its
      first pass.
    - *short crop*: fewer than `SHORT_GT` characters of normalised reference text
      (headings, running heads, dates, sign-offs). One missed line takes these
      past SpACER 0.5, so catastrophic rates are also given without them.

    Every score uses `scripts/pipeline/normalise.py` on both sides. Each model
    runs at its own recommended sampling settings (LightOn at `top_p=0.9`, the
    others at `top_p=1`); runs at other settings carry a suffix such as
    `_topp1.0` and are not read here. Choose the **run set** below: `pilot` reads
    the `sc_pilot_*` runs (50 paragraphs at 160 DPI), `grid` the full
    experiment's `sc_*` runs. The two are never mixed.
    """)
    return


@app.cell
def _():
    # The CATASTROPHE / LOOP thresholds are definitions, fixed before looking at
    # any detector. Everything else is an operating choice exposed as a control.
    CATASTROPHE = 0.5
    LOOP_LEN_RATIO = 1.5
    SHORT_GT = 50  # normalised reference characters below which a crop is "short"
    DPI_BAND = (100, 300)  # every DPI in the grid
    N_DRAWS = 50  # random k-subsets per crop when k < samples available
    N_BOOT = 500  # crop-cluster bootstrap resamples
    # Fixed model order = fixed colour and marker (reference palette slots 1-4).
    MODELS = {
        "olmOCR-2": ("#2a78d6", "o"),
        "LightOnOCR-2": ("#eb6834", "s"),
        "DeepSeek-OCR-2": ("#1baf7a", "D"),
        "Tesseract": ("#eda100", "^"),
    }
    PRESET_NAMES = {"olmocr": "olmOCR-2", "lightonocr": "LightOnOCR-2", "deepseek-ocr": "DeepSeek-OCR-2"}
    return (
        CATASTROPHE,
        DPI_BAND,
        LOOP_LEN_RATIO,
        MODELS,
        N_BOOT,
        N_DRAWS,
        PRESET_NAMES,
        SHORT_GT,
    )


@app.cell
def _(mo):
    run_set = mo.ui.radio(["pilot", "grid"], value="pilot", label="run set", inline=True)
    run_set
    return (run_set,)


@app.cell
def _(PRESET_NAMES, PROJECT_ROOT, re, run_set):
    OCR_ROOT = PROJECT_ROOT / "output" / "ocr_batches"

    # sc_pilot_<preset>_<dpi>_t<temp> (pilot) or sc_<preset>_<dpi>_t<temp> (grid),
    # as built by build_batch.py. Anything with a suffix after the temperature
    # (a run at non-recommended settings) does not match. The legacy runs on the
    # column-segment crops are analysed by the selfconsistency_* notebooks.
    _prefix = "sc_pilot_" if run_set.value == "pilot" else "sc_(?!pilot_)"
    _pat = re.compile(rf"^{_prefix}(?P<model>[a-z-]+)_(?P<dpi>\d+)_t(?P<temp>[\d.]+)$")
    RUNS = []
    for _d in sorted(OCR_ROOT.glob("sc_*")):
        _m = _pat.match(_d.name)
        if _m and _m["model"] in PRESET_NAMES:
            RUNS.append((PRESET_NAMES[_m["model"]], float(_m["temp"]), _d.name))
    # Tesseract: (model, temperature None = deterministic, dir).
    if (OCR_ROOT / "tesseract_para").exists():
        RUNS.append(("Tesseract", None, "tesseract_para"))
    return OCR_ROOT, RUNS


@app.cell
def _(OCR_ROOT, load_results, np, pd):
    def read_run(run_dir):
        """Return crop_id, sample, ocr_text, finish_reason for one run, or None.

        Older runs kept only results.csv (finish_reason in a side file, if at
        all); newer ones keep the raw batch output, which carries it.
        """
        d = OCR_ROOT / run_dir
        if (d / "results.csv").exists():
            res = pd.read_csv(d / "results.csv")
            if (d / "response_meta.csv").exists():
                meta = pd.read_csv(d / "response_meta.csv")[["custom_id", "finish_reason"]]
                res = res.merge(meta, on="custom_id", how="left")
        elif list((d / "raw").glob("*_output.jsonl")):
            res = (
                pd.DataFrame.from_dict(load_results(d / "raw"), orient="index")
                .rename_axis("custom_id")
                .reset_index()
            )
        else:
            return None
        if "finish_reason" not in res:
            res["finish_reason"] = np.nan
        res["crop_id"] = res.custom_id.str.split("__s").str[0]
        res["sample"] = res.custom_id.str.extract(r"__s(\d+)$")[0].fillna("0").astype(int)
        res["ocr_text"] = res.ocr_text.fillna("").astype(str)
        return res[["crop_id", "sample", "ocr_text", "finish_reason"]]

    return (read_run,)


@app.cell
def _(
    CATASTROPHE,
    LOOP_LEN_RATIO,
    PROJECT_ROOT,
    RUNS,
    SHORT_GT,
    gt_free_feats,
    normalise,
    pd,
    read_run,
    spacer,
    text_to_counter,
):
    gt = pd.read_csv(PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv")
    gt = gt.rename(columns={"custom_id": "crop_id"})[["crop_id", "page_id", "dpi", "gt_text"]]
    gt["gn"] = gt.gt_text.map(normalise)
    gt["base_crop"] = gt.crop_id.str.replace(r"_dpi\d+$", "", regex=True)
    _gt_counter = dict(zip(gt.crop_id, gt.gn.map(text_to_counter)))

    _frames = []
    for _model, _temp, _dir in RUNS:
        _r = read_run(_dir)
        if _r is None:
            continue
        _r = _r.merge(gt, on="crop_id", how="inner")
        _r["model"], _r["temp"], _r["run"] = _model, _temp, _dir
        _frames.append(_r)
    S = pd.concat(_frames, ignore_index=True)
    # Tesseract runs over every crop; keep only the crops the OCR models in this
    # run set cover, so every model is scored on the same crops.
    _covered = set(S.crop_id[S.model != "Tesseract"])
    S = S[(S.model != "Tesseract") | S.crop_id.isin(_covered)].reset_index(drop=True)

    S["on"] = S.ocr_text.map(normalise)
    S["spacer"] = [spacer(_gt_counter[c], text_to_counter(o)) for c, o in zip(S.crop_id, S.on)]
    S["crep"] = [gt_free_feats(t)[2] for t in S.ocr_text]
    S["capped"] = S.finish_reason.eq("length")
    S["catastrophic"] = S.spacer > CATASTROPHE
    S["short"] = S.gn.str.len() < SHORT_GT
    _proxy = S.catastrophic & (S.on.str.len() >= LOOP_LEN_RATIO * S.gn.str.len())
    LABELS = PROJECT_ROOT / "data" / "sc_labels" / "loop_labels.csv"
    if LABELS.exists():
        _lab = pd.read_csv(LABELS)[["run", "crop_id", "sample", "is_loop"]]
        S = S.merge(_lab, on=["run", "crop_id", "sample"], how="left")
    else:
        S["is_loop"] = pd.NA
    S["labelled"] = S.is_loop.notna()
    # Tesseract does not decode autoregressively, so it cannot loop by construction.
    S["loop"] = S.catastrophic & S.is_loop.fillna(_proxy).astype(bool) & S.model.ne("Tesseract")
    return LABELS, S


@app.cell
def _(S, mo):
    _inv = (
        S.groupby(["model", "temp", "run", "dpi"], dropna=False)
        .agg(crops=("crop_id", "nunique"), samples_per_crop=("sample", "nunique"))
        .reset_index()
    )
    mo.vstack([mo.md("### Inventory: every run found, by DPI"), mo.ui.table(_inv, selection=None)])
    return


@app.cell
def _(mo):
    tau = mo.ui.slider(0.05, 0.9, step=0.05, value=0.3, label="repetition threshold τ", show_value=True)
    k_sel = mo.ui.dropdown(["1", "3", "5", "10"], value="3", label="samples on flagged crops (k)")
    temp_sel = mo.ui.dropdown(["0.1", "0.5", "0.8", "1.0"], value="1.0", label="resampling temperature")
    use_cap = mo.ui.checkbox(value=True, label="also flag token-capped outputs")
    level_sel = mo.ui.dropdown(["page", "crop"], value="page", label="error level for mean/median")
    mo.hstack([tau, k_sel, temp_sel, use_cap, level_sel])
    return k_sel, level_sel, tau, temp_sel, use_cap


@app.cell
def _(DPI_BAND, S, pd):
    # One first-pass output per (model, crop): greedy where it exists, else the
    # server-default run. Tesseract's only run is its first pass.
    _single = S[S.temp.isna() | S.temp.eq(0.0)]
    _single = _single[_single["sample"] == 0]
    _single = _single.assign(_pref=_single.temp.isna().astype(int))
    first = (
        _single.sort_values("_pref")
        .drop_duplicates(["model", "crop_id"])
        .drop(columns="_pref")
        .reset_index(drop=True)
    )
    first_band = first[first.dpi.between(*DPI_BAND)]
    pd.crosstab(first_band.model, first_band.dpi)
    return first, first_band


@app.cell
def _(LABELS, first_band, mo):
    # Labelling queue: catastrophic first-pass outputs not yet labelled. Fill in
    # is_loop (1 = repetition loop, 0 = anything else) and save the rows as
    # loop_labels.csv beside it; labelled rows drop out of the queue.
    _q = first_band[first_band.catastrophic & ~first_band.labelled & first_band.model.ne("Tesseract")]
    _q = _q.assign(
        out_chars=_q.on.str.len(),
        gt_chars=_q.gn.str.len(),
        output_head=_q.ocr_text.str[:400],
        output_tail=_q.ocr_text.str[-400:],
        gt_head=_q.gt_text.str[:400],
        is_loop="",
    )[["model", "run", "crop_id", "sample", "spacer", "crep", "out_chars", "gt_chars",
       "output_head", "output_tail", "gt_head", "is_loop"]]
    _cat = first_band[first_band.catastrophic & first_band.model.ne("Tesseract")]
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    _q.to_csv(LABELS.parent / "label_queue.csv", index=False)
    mo.md(
        f"**Loop labels:** {int(_cat.labelled.sum())} of {len(_cat)} catastrophic "
        f"first-pass outputs labelled (Tesseract excluded); "
        f"{len(_q)} queued in `{(LABELS.parent / 'label_queue.csv').relative_to(LABELS.parents[2])}`."
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Detection

    *Error share* is the fraction of total SpACER carried by flagged outputs.
    Recall is measured against *loops* (labelled, see above). Precision is
    measured against *catastrophic* outputs: a flagged output that is
    catastrophic but not a loop is still worth resampling, so it counts as a hit.
    """)
    return


@app.cell
def _(N_BOOT, first_band, np, pd, tau, use_cap):
    def flag_of(df, t, cap=True):
        f = df.crep > t
        return f | df.capped if cap else f

    def cluster_boot(df, stat, n=N_BOOT, seed=0):
        """5-95% interval of stat(df) resampling base crops (all DPIs together)."""
        rng = np.random.default_rng(seed)
        groups = {b: g.index.values for b, g in df.groupby("base_crop")}
        keys = np.array(list(groups))
        vals = []
        for _ in range(n):
            idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
            vals.append(stat(df.loc[idx]))
        return np.nanquantile(vals, [0.05, 0.95])

    def det_stats(df, t, cap):
        f = flag_of(df, t, cap)
        return {
            "recall": f[df.loop].mean() if df.loop.any() else np.nan,
            "precision": df.catastrophic[f].mean() if f.any() else np.nan,
            "flag_rate": f.mean(),
            "error_share": df.spacer[f].sum() / df.spacer.sum(),
        }

    _rows = []
    for _m, _g in first_band.groupby("model"):
        _s = det_stats(_g, tau.value, use_cap.value)
        _lo, _hi = (
            cluster_boot(_g, lambda d: det_stats(d, tau.value, use_cap.value)["recall"])
            if _g.loop.any()
            else (np.nan, np.nan)
        )
        _rows.append(
            {
                "model": _m,
                "outputs": len(_g),
                "loops": int(_g.loop.sum()),
                "loops labelled": int((_g.loop & _g.labelled).sum()),
                "catastrophic": int(_g.catastrophic.sum()),
                "capped": int(_g.capped.sum()),
                **{k: round(v, 3) for k, v in _s.items()},
                "recall 5-95%": f"{_lo:.2f}-{_hi:.2f}",
            }
        )
    det_table = pd.DataFrame(_rows)

    # tau sweep for panel (a): error share vs share of outputs flagged
    TAUS = np.round(np.arange(0.05, 0.95, 0.05), 2)
    det_sweep = pd.DataFrame(
        [
            {"model": _m, "tau": t, **det_stats(_g, t, use_cap.value)}
            for _m, _g in first_band.groupby("model")
            for t in TAUS
        ]
    )
    det_table
    return cluster_boot, det_stats, det_sweep, det_table, flag_of


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Pairwise SpACER between samples

    For every sampled run, `P[crop, a, b] = SpACER(sample a → sample b)` over its
    samples, cached beside the run as `pairwise_mote.npz` together with the
    normalisation it was scored under; a cache from any other normalisation is
    rebuilt. Computed with
    mote_error; the old cotescore caches (`pairwise_cache_cotescore.npz`) are not reused.
    """)
    return


@app.cell
def _(NORMALISATION, OCR_ROOT, S, mo, np, spacer, text_to_counter):
    recompute = mo.ui.checkbox(value=False, label="force recompute pairwise caches")

    def pairwise(run_dir, force=False):
        """Return (crop_ids, P[c,a,b], G[c,a], crep[c,a]) for one sampled run."""
        cache = OCR_ROOT / run_dir / "pairwise_mote.npz"
        g = S[S.run == run_dir].sort_values(["crop_id", "sample"])
        if cache.exists() and not force:
            c = np.load(cache, allow_pickle=True)
            # A cache scored under a different normalisation (or none recorded,
            # i.e. before the shared module) is rebuilt, never reused.
            if "normalisation" in c and str(c["normalisation"]) == NORMALISATION:
                return list(c["crop_ids"]), c["P"], c["G"], c["crep"]
        # Crops with a short sample set (failed requests) are dropped, so every
        # crop has the same n and the arrays stay rectangular.
        n = int(g.groupby("crop_id")["sample"].nunique().max())
        g = g.groupby("crop_id").filter(lambda x: len(x) == n)
        crop_ids = list(dict.fromkeys(g.crop_id))
        P = np.zeros((len(crop_ids), n, n))
        G = g.spacer.values.reshape(len(crop_ids), n)
        crep = g.crep.values.reshape(len(crop_ids), n)
        for ci, (_, gg) in enumerate(g.groupby("crop_id", sort=False)):
            cs = [text_to_counter(t) for t in gg.on]
            for a in range(n):
                for b in range(a + 1, n):
                    P[ci, a, b] = spacer(cs[a], cs[b])
                    P[ci, b, a] = spacer(cs[b], cs[a])
        np.savez(
            cache, P=P, G=G, crep=crep, crop_ids=np.array(crop_ids, dtype=object), normalisation=NORMALISATION
        )
        return crop_ids, P, G, crep

    recompute
    return pairwise, recompute


@app.cell
def _(S, mo, pairwise, recompute):
    _sampled = (
        S[S.temp.gt(0)].groupby("run")["sample"].nunique().loc[lambda s: s >= 3].index.tolist()
    )
    PW = {}
    for _r in mo.status.progress_bar(_sampled, title="pairwise SpACER"):
        PW[_r] = pairwise(_r, force=recompute.value)
    return (PW,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Strategies

    Each strategy produces, per crop, `N_DRAWS` draws of the sample it would keep
    (random k-subsets, random sample orders), so metrics are averaged over draws
    and intervals come from resampling base crops.

    Every strategy is scored twice. **Crop level**: SpACER of each kept output
    against its crop's ground truth. **Page level**: the kept outputs' character
    counts are summed over each page and scored against the page's summed ground
    truth, which is mote_error's page-level SpACER. Because SpACER ignores order,
    text read into the wrong crop largely cancels at page level, and a short
    heading no longer weighs as much as a full column. The page mean is the
    average over pages.

    | strategy | what it does | OCR calls per crop |
    |---|---|---|
    | greedy | first pass only | 1 |
    | flag → medoid-k | resample flagged crops k times at T, keep the medoid | 1 + k·flag rate |
    | flag → retry ≤k | resample flagged crops until an output is under τ, at most k; medoid if none | 1 + E[draws]·flag rate |
    | all → medoid-k | k samples of every crop at T, keep the medoid, no greedy pass | k |
    """)
    return


@app.cell
def _(N_DRAWS, np):
    def medoid_draws(P, k, rng, n_draws=N_DRAWS):
        """(draws, crops) sample index of the medoid of a random k-subset."""
        n_crops, n = P.shape[:2]
        if k >= n:
            m = (P + P.transpose(0, 2, 1)).sum(2).argmin(1)
            return np.tile(m, (n_draws, 1))
        out = np.empty((n_draws, n_crops), dtype=int)
        for d in range(n_draws):
            idx = np.argsort(rng.random((n_crops, n)), axis=1)[:, :k]
            Ps = np.take_along_axis(np.take_along_axis(P, idx[:, :, None], 1), idx[:, None, :], 2)
            m = (Ps + Ps.transpose(0, 2, 1)).sum(2).argmin(1)
            out[d] = idx[np.arange(n_crops), m]
        return out

    def retry_draws(P, crep, k, tau, rng, n_draws=N_DRAWS):
        """(draws, crops) sample index kept and draws used: first sample under
        tau, else the medoid of the k drawn."""
        n_crops, n = P.shape[:2]
        pick = np.empty((n_draws, n_crops), dtype=int)
        used = np.empty((n_draws, n_crops))
        rows = np.arange(n_crops)
        for d in range(n_draws):
            idx = np.argsort(rng.random((n_crops, n)), axis=1)[:, : min(k, n)]
            ok = np.take_along_axis(crep, idx, 1) <= tau
            first_ok = ok.argmax(1)
            any_ok = ok.any(1)
            Ps = np.take_along_axis(np.take_along_axis(P, idx[:, :, None], 1), idx[:, None, :], 2)
            m = (Ps + Ps.transpose(0, 2, 1)).sum(2).argmin(1)
            pick[d] = idx[rows, np.where(any_ok, first_ok, m)]
            used[d] = np.where(any_ok, first_ok + 1, idx.shape[1])
        return pick, used

    def page_spacer(X, R, M):
        """SpACER per page from per-crop character counts.

        X: (crops, V) kept-output counts, R: (crops, V) ground-truth counts,
        M: (pages, crops) membership. Same formula as mote_error.ocr.spacer on
        the page's summed Counters: (E + |D - I|) / (2 C).
        """
        px, pr = M @ X, M @ R
        e = np.abs(px - pr).sum(1)
        di = np.abs(px.sum(1) - pr.sum(1))
        c = pr.sum(1)
        return np.where(c > 0, (e + di) / (2 * np.maximum(c, 1)), 0.0)

    return medoid_draws, page_spacer, retry_draws


@app.cell
def _(
    CATASTROPHE,
    DPI_BAND,
    N_DRAWS,
    PW,
    S,
    first,
    flag_of,
    medoid_draws,
    np,
    page_spacer,
    pd,
    retry_draws,
    spacer,
    tau,
    text_to_counter,
    use_cap,
):
    KS = [1, 3, 5, 10, 20]

    def build_units(model, temp):
        """Stack every in-band DPI where `model` has both a first pass and a
        sampled run at `temp`. Returns crop ids, base crops, greedy error,
        flags, and the stacked (P, G, crep) at the smallest shared n."""
        runs = S[(S.model == model) & S.temp.eq(temp) & S.dpi.between(*DPI_BAND)].run.unique()
        runs = [r for r in runs if r in PW]
        if not runs:
            return None
        n = min(PW[r][1].shape[1] for r in runs)
        f_idx = first[first.model == model].set_index("crop_id")
        ids, Ps, Gs, Cs = [], [], [], []
        for r in runs:
            crop_ids, P, G, crep = PW[r]
            keep = [i for i, c in enumerate(crop_ids) if c in f_idx.index]
            ids += [crop_ids[i] for i in keep]
            Ps.append(P[keep][:, :n, :n])
            Gs.append(G[keep][:, :n])
            Cs.append(crep[keep][:, :n])
        fp = f_idx.loc[ids]

        # Character counts: slots 0..n-1 are the samples, slot n the first pass.
        texts = (
            S[S.run.isin(runs) & S["sample"].lt(n)]
            .set_index(["crop_id", "sample"])
            .on
        )
        vocab = {ch: i for i, ch in enumerate(sorted(set("".join(texts)) | set("".join(fp.on)) | set("".join(fp.gn))))}

        def counts(t):
            v = np.zeros(len(vocab), dtype=np.float32)
            for ch, c in text_to_counter(t).items():
                v[vocab[ch]] = c
            return v

        X = np.zeros((len(ids), n + 1, len(vocab)), dtype=np.float32)
        for i, c in enumerate(ids):
            for a in range(n):
                X[i, a] = counts(texts.loc[(c, a)])
            X[i, n] = counts(fp.on.iloc[i])
        R = np.stack([counts(t) for t in fp.gn])

        pages = (fp.page_id + "_dpi" + fp.dpi.astype(str)).values
        page_keys, page_idx = np.unique(pages, return_inverse=True)
        M = np.zeros((len(page_keys), len(ids)), dtype=np.float32)
        M[page_idx, np.arange(len(ids))] = 1
        G = np.concatenate(Gs)
        return {
            "crop_ids": np.array(ids),
            "base": fp.base_crop.values,
            "page_base": np.array([k.rsplit("_dpi", 1)[0] for k in page_keys]),
            "short": fp.short.to_numpy(),
            "g0": fp.spacer.values,
            "flag": flag_of(fp, tau.value, use_cap.value).values,
            "P": np.concatenate(Ps),
            "G": np.concatenate([G, fp.spacer.values[:, None]], axis=1),
            "crep": np.concatenate(Cs),
            "X": X,
            "R": R,
            "M": M,
        }

    def score(u, pick):
        """(draws, crops) slot choice -> crop errors and page errors."""
        rows = np.arange(pick.shape[1])
        crop = u["G"][rows, pick]
        page = np.stack([page_spacer(u["X"][rows, p], u["R"], u["M"]) for p in pick])
        return crop, page

    def strategies(u, seed=0):
        """{name: (crop errors, calls per crop, page errors)}, errors as
        (draws, units), for one model/temperature."""
        rng = np.random.default_rng(seed)
        n = u["P"].shape[1]
        crop, page = score(u, np.full((1, len(u["g0"])), n))
        out = {"greedy": (np.tile(crop, (N_DRAWS, 1)), 1.0, np.tile(page, (N_DRAWS, 1)))}
        for k in [k for k in KS if k <= n]:
            med = medoid_draws(u["P"], k, rng)
            crop, page = score(u, np.where(u["flag"], med, n))
            out[f"flag → medoid-{k}"] = (crop, 1 + k * u["flag"].mean(), page)
            pick, used = retry_draws(u["P"], u["crep"], k, tau.value, rng)
            crop, page = score(u, np.where(u["flag"], pick, n))
            out[f"flag → retry ≤{k}"] = (crop, 1 + (used * u["flag"]).mean(), page)
            crop, page = score(u, med)
            out[f"all → medoid-{k}"] = (crop, float(k), page)
        return out

    def summarise(draws, mask=None):
        out = {
            "mean": draws.mean(1).mean(),
            "median": np.median(draws, 1).mean(),
            "catastrophic_%": 100 * (draws > CATASTROPHE).mean(),
        }
        if mask is not None:
            out["catastrophic_% excl. short"] = 100 * (draws[:, mask] > CATASTROPHE).mean()
        return out

    STRATS = {}
    for (_m, _t), _ in S[S.temp.gt(0)].groupby(["model", "temp"]):
        _u = build_units(_m, _t)
        if _u is not None:
            STRATS[(_m, _t)] = (_u, strategies(_u))

    # The vectorised page score must agree with mote_error on the greedy pass.
    for (_m, _t), (_u, _st) in STRATS.items():
        _p0 = _st["greedy"][2][0]
        _M = _u["M"].astype(bool)
        for _pg in range(min(5, len(_p0))):
            _sel = np.where(_M[_pg])[0]
            _f = first[first.model == _m].set_index("crop_id").loc[_u["crop_ids"][_sel]]
            _ref = sum((text_to_counter(t) for t in _f.gn), start=text_to_counter(""))
            _pred = sum((text_to_counter(t) for t in _f.on), start=text_to_counter(""))
            assert np.isclose(spacer(_ref, _pred), _p0[_pg], atol=1e-6), (_m, _t, _pg)

    strat_table = pd.DataFrame(
        [
            {
                "model": m,
                "T": t,
                "crops": len(u["g0"]),
                "pages": u["M"].shape[0],
                "strategy": name,
                "calls/crop": round(calls, 3),
                **{k: round(v, 4) for k, v in summarise(d, ~u["short"]).items()},
                "page mean": round(pg.mean(1).mean(), 4),
                "page median": round(np.median(pg, 1).mean(), 4),
            }
            for (m, t), (u, st) in STRATS.items()
            for name, (d, calls, pg) in st.items()
        ]
    )
    strat_table
    return KS, STRATS, strat_table, summarise


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Headline figure

    (a) share of total error in flagged outputs against the share of first-pass
    outputs flagged, as τ sweeps;
    the filled marker is the chosen τ. (b) catastrophic outputs, short crops
    excluded, against OCR calls per crop: each line runs greedy → flag → medoid-k
    for k = 1, 3, 5, 10, 20, and the hollow marker is the medoid of the most
    samples on every crop. Short crops are left out because one missed line takes
    them past SpACER 0.5, which would make the panel about headings rather than
    repair. (c) mean (solid) and median (dashed) error of the medoid of the most
    samples against sampling temperature, with greedy at T=0, up to T=1 (at T=2
    output is degenerate and the axis would be lost). Tesseract appears as
    horizontal reference lines at its mean and median. DPIs in the run set are
    pooled; Tesseract is scored on the same crops and DPIs as the sampled models.
    """)
    return


@app.cell
def _(
    DPI_BAND,
    KS,
    MODELS,
    PROJECT_ROOT,
    STRATS,
    det_sweep,
    first,
    first_band,
    flag_of,
    level_sel,
    np,
    plt,
    spacer,
    summarise,
    tau,
    temp_sel,
    text_to_counter,
    use_cap,
):
    TEXT, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e2dc"
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
        }
    )
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)

    # Tesseract, the greedy-only baseline, scored on the DPIs the sampled
    # models cover so panels (b) and (c) compare like with like.
    _dpis = {int(c.rsplit("_dpi", 1)[1]) for u, _ in STRATS.values() for c in u["crop_ids"]}
    _tess = first[first.model.eq("Tesseract") & first.dpi.isin(_dpis)]
    _tess_pages = [
        spacer(sum(map(text_to_counter, g.gn), text_to_counter("")), sum(map(text_to_counter, g.on), text_to_counter("")))
        for _, g in _tess.groupby(["page_id", "dpi"])
    ]

    # (a) detection
    for _m, (_col, _mk) in MODELS.items():
        _d = det_sweep[det_sweep.model == _m]
        if _d.empty:
            continue
        ax_a.plot(100 * _d.flag_rate, 100 * _d.error_share, color=_col, lw=2, label=_m)
        _g = first_band[first_band.model == _m]
        _f = flag_of(_g, tau.value, use_cap.value)
        ax_a.plot(
            100 * _f.mean(), 100 * _g.spacer[_f].sum() / _g.spacer.sum(),
            _mk, color=_col, ms=7, mec="white", mew=1.5,
        )
    ax_a.set(xlabel="outputs flagged (%)", ylabel="share of total error (%)", ylim=(0, 102))
    ax_a.set_title("(a) detection", loc="left", color=TEXT)

    # (b) cost vs catastrophe, at the chosen resampling temperature
    _T = float(temp_sel.value)
    for _m, (_col, _mk) in MODELS.items():
        if _m == "Tesseract":
            if len(_tess):
                _nm = ~_tess.short
                ax_b.plot(1, 100 * _tess.catastrophic[_nm].mean(), _mk, color=_col, ms=7, mec="white", mew=1.5)
            continue
        if (_m, _T) not in STRATS:
            continue
        _st = STRATS[(_m, _T)][1]
        _names = ["greedy"] + [f"flag → medoid-{k}" for k in KS if f"flag → medoid-{k}" in _st]
        _mask = ~STRATS[(_m, _T)][0]["short"]
        _x = [_st[n][1] for n in _names]
        _y = [summarise(_st[n][0], _mask)["catastrophic_% excl. short"] for n in _names]
        ax_b.plot(_x, _y, "-" + _mk, color=_col, lw=2, ms=6, mec="white", mew=1.5, label=_m)
        _all = max((k for k in KS if f"all → medoid-{k}" in _st), default=None)
        if _all:
            ax_b.plot(
                _st[f"all → medoid-{_all}"][1],
                summarise(_st[f"all → medoid-{_all}"][0], _mask)["catastrophic_% excl. short"],
                _mk, mfc="white", mec=_col, mew=1.5, ms=7,
            )
    ax_b.set_xscale("log")
    ax_b.set_xticks([1, 1.5, 2, 3, 5, 10], ["1", "1.5", "2", "3", "5", "10"])
    ax_b.xaxis.set_minor_locator(plt.NullLocator())
    ax_b.set(xlabel="OCR calls per crop", ylabel="catastrophic, excl. short crops (%)")
    ax_b.set_title(f"(b) repair at T={_T:g}", loc="left", color=TEXT)

    # (c) temperature
    for _m, (_col, _mk) in MODELS.items():
        _pts = sorted(t for (m, t) in STRATS if m == _m and t <= 1.0)
        if not _pts:
            continue
        _lvl = 2 if level_sel.value == "page" else 0
        _u0 = STRATS[(_m, _pts[0])][1]["greedy"][_lvl]
        _xs, _mean, _med = [0.0], [summarise(_u0)["mean"]], [summarise(_u0)["median"]]
        for _t in _pts:
            _st = STRATS[(_m, _t)][1]
            _key = max((k for k in KS if f"all → medoid-{k}" in _st), default=None)
            _s = summarise(_st[f"all → medoid-{_key}"][_lvl])
            _xs.append(_t)
            _mean.append(_s["mean"])
            _med.append(_s["median"])
        ax_c.plot(_xs, _mean, "-" + _mk, color=_col, lw=2, ms=6, mec="white", mew=1.5, label=_m)
        ax_c.plot(_xs, _med, "--" + _mk, color=_col, lw=2, ms=6, mec="white", mew=1.5)
    if len(_tess):
        _tv = np.array(_tess_pages) if level_sel.value == "page" else _tess.spacer.values
        _tc = MODELS["Tesseract"][0]
        ax_c.axhline(_tv.mean(), color=_tc, lw=1.5, ls="-", zorder=1)
        ax_c.axhline(np.median(_tv), color=_tc, lw=1.5, ls="--", zorder=1)
    ax_c.set_yscale("log")
    ax_c.yaxis.set_major_locator(plt.LogLocator(subs=(1, 2, 5)))
    ax_c.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_c.yaxis.set_minor_locator(plt.NullLocator())
    ax_c.set(xlabel="sampling temperature", ylabel=f"{level_sel.value} SpACER (mean —, median --)")
    ax_c.set_title("(c) temperature, medoid-of-k", loc="left", color=TEXT)

    # One legend entry per model present, drawn as marker + line so it matches
    # every panel (Tesseract appears only as a marker).
    _present = [m for m in MODELS if (first_band.model == m).any()]
    _h = [
        plt.Line2D([], [], color=MODELS[m][0], marker=MODELS[m][1], lw=2, ms=6, mec="white", mew=1.5)
        for m in _present
    ]
    fig.legend(_h, _present, loc="outside lower center", ncol=len(_present), frameon=False)
    fig.suptitle(f"{DPI_BAND[0]}–{DPI_BAND[1]} DPI pooled", x=0.99, ha="right", fontsize=7, color=MUTED)

    _out = PROJECT_ROOT / "data" / "figures"
    _out.mkdir(parents=True, exist_ok=True)
    fig.savefig(_out / "medoid_selection_headline.pdf", bbox_inches="tight")
    fig.savefig(_out / "medoid_selection_headline.png", dpi=200, bbox_inches="tight")
    fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Headline numbers

    One row per sampled model at the chosen τ, k and temperature, with 5–95%
    intervals from resampling base crops (crop-level columns) or base pages
    (page-level columns). Catastrophic rates are crop-level, since a page is
    rarely catastrophic as a whole; they are also given without short crops,
    which one missed line takes past 0.5. Mean and median are
    reported at both levels; the sentence uses the level chosen above. Ranges in
    the sentence run across models.
    """)
    return


@app.cell
def _(
    CATASTROPHE,
    STRATS,
    cluster_boot,
    det_stats,
    first_band,
    k_sel,
    level_sel,
    mo,
    np,
    pd,
    tau,
    temp_sel,
    use_cap,
):
    def boot_ci(base, a, b, fn, n=500, seed=0):
        """5-95% interval of fn(b) - fn(a) over crop-cluster resamples."""
        rng = np.random.default_rng(seed)
        keys, inv = np.unique(base, return_inverse=True)
        members = [np.where(inv == i)[0] for i in range(len(keys))]
        vals = []
        for _ in range(n):
            idx = np.concatenate([members[i] for i in rng.integers(0, len(keys), len(keys))])
            vals.append(fn(b[:, idx]) - fn(a[:, idx]))
        return np.quantile(vals, [0.05, 0.95])

    _cat = lambda d: 100 * (d > CATASTROPHE).mean()
    _mean = lambda d: d.mean()
    _med = lambda d: np.median(d, 1).mean()

    _T, _k = float(temp_sel.value), int(k_sel.value)
    _rows = []
    for (_m, _t), (_u, _st) in STRATS.items():
        if _t != _T or f"flag → medoid-{_k}" not in _st:
            continue
        _g = first_band[first_band.model == _m]
        _det = det_stats(_g, tau.value, use_cap.value)
        _g0, _, _pg0 = _st["greedy"]
        _fix, _calls, _pfix = _st[f"flag → medoid-{_k}"]
        _kmax = max(int(n.split("-")[-1]) for n in _st if n.startswith("all → medoid-"))
        _all, _, _pall = _st[f"all → medoid-{_kmax}"]
        _cg, _cf = _cat(_g0), _cat(_fix)
        _nm = ~_u["short"]
        _rows.append(
            {
                "model": _m,
                "loop recall %": round(100 * _det["recall"], 1),
                "recall 5-95%": "{:.0f}-{:.0f}".format(
                    *100 * cluster_boot(_g, lambda d: det_stats(d, tau.value, use_cap.value)["recall"])
                ),
                "flagged %": round(100 * _det["flag_rate"], 2),
                "error share %": round(100 * _det["error_share"], 1),
                "catastrophic % greedy → fix": f"{_cg:.2f} → {_cf:.2f}",
                "catastrophic reduction %": round(100 * (1 - _cf / _cg), 1) if _cg else np.nan,
                "Δcat 5-95% (pp)": "{:+.2f} to {:+.2f}".format(*boot_ci(_u["base"], _g0, _fix, _cat)),
                "catastrophic % excl. short": f"{_cat(_g0[:, _nm]):.2f} → {_cat(_fix[:, _nm]):.2f}",
                "extra calls %": round(100 * (_calls - 1), 1),
                "all-crop k": _kmax,
                "Δmean all→medoid": round(_mean(_all) - _mean(_g0), 4),
                "Δmean 5-95%": "{:+.4f} to {:+.4f}".format(*boot_ci(_u["base"], _g0, _all, _mean)),
                "Δmedian all→medoid": round(_med(_all) - _med(_g0), 4),
                "Δmedian 5-95%": "{:+.4f} to {:+.4f}".format(*boot_ci(_u["base"], _g0, _all, _med)),
                "pages": _pg0.shape[1],
                "page mean greedy": round(_mean(_pg0), 4),
                "page Δmean flag→fix": round(_mean(_pfix) - _mean(_pg0), 4),
                "page Δmean all→medoid": round(_mean(_pall) - _mean(_pg0), 4),
                "page Δmean 5-95%": "{:+.4f} to {:+.4f}".format(*boot_ci(_u["page_base"], _pg0, _pall, _mean)),
                "page median greedy": round(_med(_pg0), 4),
                "page Δmedian all→medoid": round(_med(_pall) - _med(_pg0), 4),
                "page Δmedian 5-95%": "{:+.4f} to {:+.4f}".format(*boot_ci(_u["page_base"], _pg0, _pall, _med)),
            }
        )
    headline = pd.DataFrame(_rows)

    def _rng(col, fmt="{:.0f}"):
        v = headline[col].dropna()
        if v.empty:
            return "n/a"
        lo, hi = v.min(), v.max()
        return fmt.format(lo) if np.isclose(lo, hi) else f"{fmt.format(lo)}–{fmt.format(hi)}"

    _lvl = level_sel.value
    _pre = "page " if _lvl == "page" else ""
    if headline.empty:
        _sentence = mo.md("_No sampled model has a run at this temperature yet._")
    else:
        _sentence = mo.md(
            f"> Across {len(headline)} sampled model(s), repetition loops were detected "
            f"with {_rng('loop recall %')}% recall while flagging {_rng('flagged %', '{:.1f}')}% of "
            f"outputs, which carry {_rng('error share %')}% of all error "
            f"(τ = {tau.value:g}{', or token-capped' if use_cap.value else ''}). Resampling only "
            f"the flagged crops {_k} time(s) at T = {_T:g} and keeping the medoid cut catastrophic "
            f"outputs by {_rng('catastrophic reduction %')}% for {_rng('extra calls %', '{:.0f}')}% "
            f"more OCR calls. Taking the medoid of every crop's samples at T = {_T:g} changed the "
            f"{_lvl}-level mean error by {_rng(_pre + 'Δmean all→medoid', '{:+.3f}')} and the median by "
            f"{_rng(_pre + 'Δmedian all→medoid', '{:+.4f}')} relative to greedy decoding."
        )
    mo.vstack([mo.ui.table(headline, selection=None), _sentence])
    return (headline,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Caveats to carry into the paper

    - The pilot (`sc_pilot_*`) is 50 paragraphs at 160 DPI: 44 random, one
      front-page masthead and the 5 longest, so long crops are over-represented.
      It checks mechanics and cost; effect sizes come from the grid.
    - Doubleword rejects `n`, so every sample is its own request.
    - olmOCR's own pipeline already retries at rising temperature when an
      output does not finish normally; the repair strategy here generalises that
      with a repetition flag that also catches loops ending before the cap.
    - Medians are averaged over draws (each draw's median, then the mean), not the
      median of per-crop expectations.
    """)
    return


if __name__ == "__main__":
    app.run()
