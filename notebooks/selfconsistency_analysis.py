# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "numpy",
#     "pillow",
#     "matplotlib",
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
    from PIL import Image
    from sklearn.metrics import average_precision_score, roc_auc_score
    from cotescore.ocr import spacer, text_to_counter

    return (
        Image,
        Path,
        average_precision_score,
        mo,
        np,
        pd,
        plt,
        re,
        roc_auc_score,
        spacer,
        text_to_counter,
    )


@app.cell
def _(mo):
    mo.md("""
    # Self-consistency as a GT-free quality signal

    Each of 425 crops (160 DPI) was OCR'd **30 times** at temperature 1.0.
    **Instability** = mean pairwise SpACER among a crop's samples — how much
    the model disagrees with *itself*, computed with no ground truth.
    **true_spacer** = mean SpACER of the samples vs the GT — the quality we
    want to predict without GT.
    """)
    return


@app.cell
def _(Path, pd, re):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    BATCH_DIR = PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops" / "selfconsistency_160"
    CACHE_NPZ = BATCH_DIR / "pairwise_cache_cotescore.npz"

    results = pd.read_csv(BATCH_DIR / "results.csv")
    manifest = pd.read_csv(PROJECT_ROOT / "data" / "selfconsistency_160" / "manifest.csv")
    df = manifest.merge(results, on="custom_id", how="left")
    df["ocr_text"] = df["ocr_text"].fillna("")

    def normalize(t):
        return re.sub(r"\s+", " ", str(t).lower()).strip()

    df["ocr_norm"] = df["ocr_text"].map(normalize)
    df["gt_norm"] = df["gt_text"].map(normalize)
    return CACHE_NPZ, PROJECT_ROOT, df


@app.cell
def _(mo):
    recompute = mo.ui.checkbox(value=False, label="force recompute pairwise cache")
    recompute
    return (recompute,)


@app.cell
def _(CACHE_NPZ, df, np, recompute, spacer, text_to_counter):
    # Always build the cache at the FULL sample count. The "how many samples"
    # question is answered downstream by RE-SLICING this cached matrix (the k
    # slider in section 1, the bootstrap in section 2) -- never by shrinking
    # the cache. So don't hand-edit a smaller number here expecting the plots
    # to change: with the cache already on disk this block just reloads it,
    # and a smaller value would only (wrongly) rescale the normalisation.
    N_BUILD = int(df.groupby("base_custom_id")["sample"].size().max())

    if CACHE_NPZ.exists() and not recompute.value:
        cache = np.load(CACHE_NPZ, allow_pickle=True)
        P = cache["P"]              # (n_crops, N, N) pairwise instability
        G = cache["G"]              # (n_crops, N) sample-vs-GT spacer
        base_order = list(cache["base_order"])
        cache_status = f"loaded pairwise cache for {len(base_order)} crops"
    else:
        base_order = list(dict.fromkeys(df["base_custom_id"]))
        n = len(base_order)
        P = np.zeros((n, N_BUILD, N_BUILD), dtype=float)
        G = np.zeros((n, N_BUILD), dtype=float)
        for ci_c, bid_c in enumerate(base_order):
            grp_c = df[df["base_custom_id"] == bid_c].sort_values("sample")
            texts = grp_c["ocr_norm"].tolist()[:N_BUILD]
            counters = [text_to_counter(t) for t in texts]
            gtc = text_to_counter(grp_c["gt_norm"].iloc[0])
            for ia in range(len(counters)):
                G[ci_c, ia] = spacer(gtc, counters[ia])
                for ib in range(ia + 1, len(counters)):
                    # Full matrix: store both directions separately. SpACER is
                    # asymmetric (its denominator/deletion term use the first
                    # arg as reference), so filling both cells makes the
                    # off-diagonal mean the symmetric average automatically.
                    P[ci_c, ia, ib] = spacer(counters[ia], counters[ib])
                    P[ci_c, ib, ia] = spacer(counters[ib], counters[ia])
        np.savez(CACHE_NPZ, P=P, G=G, base_order=np.array(base_order, dtype=object))
        cache_status = f"computed + cached pairwise matrices for {n} crops"

    # Derive the true sample count from the cached array so nothing downstream
    # can drift from what's actually on disk.
    N_CACHED = P.shape[1]
    return G, N_CACHED, P, base_order, cache_status


@app.cell
def _(G, N_CACHED, P, base_order, cache_status, df, mo, pd):
    # Full-sample summary from the cached matrices. This `crop` table is the
    # full-N view used by the triage and distribution sections; the headline
    # scatter below is re-sliceable via the k slider.
    full_instability = P.sum(axis=(1, 2)) / (N_CACHED * (N_CACHED - 1))
    true_spacer = G.mean(axis=1)
    ssu_lookup = df.drop_duplicates("base_custom_id").set_index("base_custom_id")["ssu_id"]

    crop = pd.DataFrame({
        "base_custom_id": base_order,
        "ssu_id": [ssu_lookup[b] for b in base_order],
        "instability": full_instability,
        "true_spacer": true_spacer,
    })
    crop["ssu_type"] = crop["ssu_id"].apply(
        lambda s: "masthead" if "masthead" in s else ("other" if "other" in s else "col")
    )
    spearman_full = crop["instability"].rank().corr(crop["true_spacer"].rank())
    mo.md(f"{cache_status}. **Spearman(instability, true_spacer) = {spearman_full:.3f}** (full {N_CACHED} samples).")
    return (crop,)


@app.cell
def _(mo):
    mo.md("""
    ## Using instability to track quality

    Drag the **k** slider to rebuild the scatter and its Spearman from only
    the first *k* of the cached samples. This uses the cache and is not re-computed
    """)
    return


@app.cell
def _(N_CACHED, mo):
    k_display = mo.ui.slider(start=2, stop=N_CACHED, step=1, value=N_CACHED,
                             label="k (samples used in the scatter)")
    k_display
    return (k_display,)


@app.cell
def _(G, P, crop, k_display, pd, plt):
    kd = k_display.value
    inst_k = P[:, :kd, :kd].sum(axis=(1, 2)) / (kd * (kd - 1))
    tsp_k = G[:, :kd].mean(axis=1)
    sp = pd.Series(inst_k).rank().corr(pd.Series(tsp_k).rank())

    fig1, ax1 = plt.subplots(figsize=(6.5, 5.5))
    colors = {"col": "tab:blue", "masthead": "tab:red", "other": "tab:green"}
    eps = 1e-3
    types = crop["ssu_type"].values
    for t in ["col", "masthead", "other"]:
        mask = types == t
        ax1.scatter(inst_k[mask] + eps, tsp_k[mask] + eps, s=18, alpha=0.6, color=colors[t], label=t)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("instability (mean pairwise SpACER, GT-free)")
    ax1.set_ylabel("true_spacer (vs GT)")
    ax1.set_title(f"instability vs true quality  (k={kd}, Spearman {sp:.3f})")
    ax1.legend()
    ax1.grid(alpha=0.3, which="both")
    fig1.tight_layout()
    fig1
    return


@app.cell
def _(mo):
    mo.md(f"""
    ## Estimating the number of needed repititions

    This section estimates the number of prediction repititions needed for a reliable estimate of quality

    - **Spearman vs true_spacer** (threshold-free)
    - **Average Precision** — detecting the rare *bad* crops. May not be reliable unless there are sufficiant 'bad' results
    - **ROC-AUC** — optimistic under imbalance, shown for reference.

    Bands are ±1 std over bootstrap draws.
    """)
    return


@app.cell
def _(mo):
    bad_threshold = mo.ui.slider(start=0.1, stop=1.0, step=0.05, value=0.2,
                                 label="bad-crop label: true_spacer >")
    bad_threshold
    return (bad_threshold,)


@app.cell
def _(
    G,
    N_CACHED,
    P,
    average_precision_score,
    bad_threshold,
    np,
    plt,
    roc_auc_score,
):
    true_sp = G.mean(axis=1)
    y_bad = (true_sp > bad_threshold.value).astype(int)
    n_bad = int(y_bad.sum())

    def k_instability(idx):
        """Per-crop instability using only sample indices `idx` (vectorised)."""
        sub = P[:, idx][:, :, idx]  # (n_crops, k, k)
        k = len(idx)
        return sub.sum(axis=(1, 2)) / (k * (k - 1))

    rng = np.random.default_rng(0)
    ks = [k for k in [2, 3, 5, 8, 12, 16, 20, 25, 30] if k <= N_CACHED]
    n_boot = 40
    ap_m, ap_s, roc_m, roc_s, spr_m, spr_s = ([] for _ in range(6))
    for k in ks:
        aps, rocs, sprs = [], [], []
        for _ in range(n_boot):
            idx = rng.choice(N_CACHED, size=k, replace=False)
            inst = k_instability(idx)
            if n_bad > 0:
                aps.append(average_precision_score(y_bad, inst))
                rocs.append(roc_auc_score(y_bad, inst))
            # spearman vs continuous true_spacer
            sprs.append(np.corrcoef(inst.argsort().argsort(), true_sp.argsort().argsort())[0, 1])
        ap_m.append(np.mean(aps) if aps else np.nan); ap_s.append(np.std(aps) if aps else 0)
        roc_m.append(np.mean(rocs) if rocs else np.nan); roc_s.append(np.std(rocs) if rocs else 0)
        spr_m.append(np.mean(sprs)); spr_s.append(np.std(sprs))

    fig2, ax2 = plt.subplots(figsize=(7.5, 5))
    for m, s, lab, c in [
        (ap_m, ap_s, f"Average Precision (n_bad={n_bad})", "tab:red"),
        (roc_m, roc_s, "ROC-AUC", "tab:orange"),
        (spr_m, spr_s, "Spearman vs true_spacer", "tab:blue"),
    ]:
        m = np.array(m); s = np.array(s)
        ax2.plot(ks, m, marker="o", color=c, label=lab)
        ax2.fill_between(ks, m - s, m + s, color=c, alpha=0.15)
    ax2.axhline(y_bad.mean(), ls=":", color="gray", label=f"AP baseline ({y_bad.mean():.3f})")
    ax2.set_xlabel("number of samples (k)")
    ax2.set_ylabel("score")
    ax2.set_title("Detection quality vs repetitions (bootstrapped)")
    ax2.set_ylim(0, 1.02)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. Where it fails → a ground-truth-error finder

    We rank by **excess = true_spacer − instability**: how much worse a
    crop scores against the GT than against *itself*, in the same SpACER
    units. A large positive excess means the model is comparatively
    stable/confident but the GT still disagrees — often because the **GT**
    is wrong (e.g. the masthead header-number scope issue), not the model.
    This down-weights crops that are legitimately hard (high on both axes)
    and near-perfect crops (tiny on both), surfacing the genuine
    confident-vs-GT mismatches.

    These candidates are the human-in-the-loop queue: confirm, correct the
    GT, re-score, release a cleaned dataset.
    """)
    return


@app.cell
def _(crop, mo):
    triage = crop.assign(
        excess=crop["true_spacer"] - crop["instability"]
    ).sort_values("excess", ascending=False)
    candidates = triage[
        ["base_custom_id", "ssu_id", "ssu_type", "instability", "true_spacer", "excess"]
    ].head(5)
    mo.vstack([
        mo.md("**Top GT-error / confident-miss candidates** (largest `true_spacer − instability`):"),
        mo.ui.table(candidates.round(4), page_size=25, selection=None),
    ])
    return (triage,)


@app.cell
def _(mo):
    mo.md("""
    ### Inspect a candidate

    Pick a candidate to judge: does the (stable) model output look right
    while the GT looks wrong → **GT fix**; or is the model confidently
    wrong → **genuine miss**? The representative sample shown is the
    medoid — the sample closest to all the others, i.e. the model's
    consensus reading.
    """)
    return


@app.cell
def _(mo, triage):
    cand_pick = mo.ui.dropdown(
        options=list(triage["base_custom_id"].head(25)),
        value=triage["base_custom_id"].iloc[0],
        label="candidate",
    )
    cand_pick
    return (cand_pick,)


@app.cell
def _(Image, P, PROJECT_ROOT, base_order, cand_pick, df, mo):
    bid_i = cand_pick.value
    ci_i = base_order.index(bid_i)
    grp_i = df[df["base_custom_id"] == bid_i].sort_values("sample").reset_index(drop=True)

    # medoid sample = smallest total distance to the others
    medoid = int(P[ci_i].sum(axis=1).argmin())
    rep_text = grp_i["ocr_text"].iloc[medoid]
    gt_text_i = grp_i["gt_text"].iloc[0]

    img = Image.open(PROJECT_ROOT / grp_i["crop_path"].iloc[0])
    header = mo.md(f"**{bid_i}**  ({grp_i['ssu_id'].iloc[0]})  — crop {img.width}x{img.height}px")
    gt_panel = mo.vstack([mo.md("**GT text**"), mo.md(gt_text_i)])
    ocr_panel = mo.vstack([mo.md("**Model consensus (medoid sample)**"), mo.md(rep_text)])
    mo.vstack([header, mo.image(img), mo.hstack([gt_panel, ocr_panel], justify="start", gap=3)])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. Instability distribution by region type
    """)
    return


@app.cell
def _(crop, plt):
    fig3, ax3 = plt.subplots(figsize=(6.5, 4.5))
    order = ["col", "other", "masthead"]
    data = [crop.loc[crop["ssu_type"] == t, "instability"].values for t in order]
    ax3.boxplot(data, tick_labels=order, showfliers=True)
    ax3.set_ylabel("instability")
    ax3.set_title("Self-instability by region type")
    ax3.grid(alpha=0.3, axis="y")
    fig3.tight_layout()
    fig3
    return


@app.cell
def _(mo):
    mo.md("""
    ## Caveats

    - The "bad" class is small (see `n_bad` on the AP plot), so AP/ROC at
      any single k carry wide error bars — read the *shape* of the k-curve,
      not the third decimal.
    - Instability only catches errors the model is *uncertain* about. It is
      blind to confident errors — which is exactly why the excess view is
      useful: the confident "misses" are disproportionately GT problems,
      not model failures.
    - One title, one DPI (160), one temperature (1.0). The temperature sets
      how much good crops wobble; a different model or temperature would
      shift the absolute instability scale.
    """)
    return


if __name__ == "__main__":
    app.run()
