# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "pandas",
#     "numpy",
#     "pillow",
#     "scipy",
#     "scikit-learn",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import gzip
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from PIL import Image
    from scipy import ndimage
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
        precision_recall_curve,
        confusion_matrix,
    )

    return (
        GroupKFold,
        Image,
        Path,
        RandomForestClassifier,
        average_precision_score,
        confusion_matrix,
        gzip,
        mo,
        ndimage,
        np,
        pd,
        plt,
        precision_recall_curve,
        roc_auc_score,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Hallucination detector (proof of concept)

        Goal: flag OCR outputs that have collapsed (repetition loops / wild
        over-generation) **without using the ground truth**, so those boxes
        can be automatically re-run across the full dataset where no GT
        exists.

        Every feature below is derived only from things available at
        inference time — the crop image, the OCR output text, the DPI it was
        run at, and (for model B) the region class from the upstream parser.
        The ground truth is used **only** to build the training label, never
        as a feature.
        """
    )
    return


@app.cell
def _(Path, pd):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    BATCH_DIR = PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops" / "dpi_olmocr"
    SCORED_CSV = BATCH_DIR / "cer_by_dpi.csv"
    FEAT_CACHE = BATCH_DIR / "hallucination_features.csv"
    META_CSV = BATCH_DIR / "response_meta.csv"

    scored = pd.read_csv(SCORED_CSV)
    scored["ocr_text"] = scored["ocr_text"].fillna("")
    return FEAT_CACHE, META_CSV, PROJECT_ROOT, scored


@app.cell
def _(mo):
    mo.md(
        """
        ## Feature extraction

        Computed once per crop and cached to CSV (tick the box to force a
        rebuild). Runs Otsu binarisation to separate ink from paper, then
        derives:

        **Image (from the actual DPI-scaled crop that was OCR'd):**
        `width, height, area, shape_metric` (the `(w/h + h/w)/2` from the
        DPI notebook), `ink_pixels`, `ink_ratio` (dark fraction),
        `mean_intensity`, `std_intensity` (contrast), `cc_count` (connected
        ink blobs ≈ rough glyph count).

        **Text (from the OCR output only):** `out_chars`, `out_words`,
        `comp_ratio` (gzip size / raw size — low means repetitive),
        `rep_trigram` (fraction of repeated word-trigrams).

        **Cross terms (the core hallucination signal):**
        `out_chars_per_ink`, `out_chars_per_area` — output text volume vs.
        how much writing the image can actually hold.

        **API-derived (free from the Doubleword response):**
        `is_length_finish` (did generation hit the token cap?),
        `completion_tokens` (the model's own output length) — see the
        confidence note below.

        `dpi` is deliberately **not** a feature (see the note on the feature
        list further down).
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Aside: does Doubleword give us a confidence score?

        Checked directly against raw batch responses, and then probed
        explicitly. The answer:

        - **No token logprobs — confirmed unavailable on this endpoint.** A
          control request (no logprobs) succeeds, but `logprobs: true`,
          `logprobs: true` + `top_logprobs: 1`, and the legacy integer
          `logprobs: 5` all get rejected (HTTP 400/422). The Doubleword
          olmocr endpoint simply doesn't expose per-token confidence, so
          logprob-based detection isn't an option here.
        - **`finish_reason` is there, and it's a useful free tripwire.** Only
          11 / 5100 rows came back `"length"` (hit the 4096-token cap), but
          **82%** of those had SpACER > 0.5 and **55%** SpACER > 1 — i.e.
          near-zero false positives. The catch is recall: it only flags ~30%
          of the true collapses, because most repetition loops still stop on
          their own and return `"stop"`. So it's an excellent *"definitely
          re-run these"* override, not a standalone detector. It's included
          as the `is_length_finish` feature.
        - **`usage.completion_tokens` is there too** — the model's native
          output length, included as a feature (a tokeniser-space cousin of
          `out_chars`).

        With logprobs ruled out, the remaining routes to a confidence
        signal are the feature model below (single-pass, cheap) and
        self-consistency (re-run each crop 2-3x and flag disagreement —
        more robust, but N-times the inference).
        """
    )
    return


@app.cell
def _(mo):
    recompute = mo.ui.checkbox(value=False, label="force feature recompute")
    recompute
    return (recompute,)


@app.cell
def _(Image, gzip, ndimage, np):
    def otsu_threshold(gray_u8):
        """Vectorised Otsu threshold on a uint8 grayscale array."""
        hist = np.bincount(gray_u8.ravel(), minlength=256).astype(float)
        total = gray_u8.size
        w = np.cumsum(hist)
        mu = np.cumsum(hist * np.arange(256))
        mu_t = mu[-1]
        denom = w * (total - w)
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma = (mu_t * w - mu) ** 2 / np.where(denom == 0, np.nan, denom)
        return int(np.nanargmax(sigma))

    def image_features(path):
        img = Image.open(path).convert("L")
        gray = np.asarray(img, dtype=np.uint8)
        h, w = gray.shape
        area = int(h * w)
        thresh = otsu_threshold(gray)
        ink = gray < thresh  # dark pixels = ink
        ink_pixels = int(ink.sum())
        lab, n = ndimage.label(ink)
        if n > 0:
            sizes = np.bincount(lab.ravel())[1:]
            cc_count = int((sizes >= 3).sum())  # drop specks < 3px
        else:
            cc_count = 0
        return {
            "width": w,
            "height": h,
            "area": area,
            "shape_metric": (w / h + h / w) / 2,
            "ink_pixels": ink_pixels,
            "ink_ratio": ink_pixels / area,
            "mean_intensity": float(gray.mean()),
            "std_intensity": float(gray.std()),
            "cc_count": cc_count,
        }

    def text_features(text):
        text = str(text)
        out_chars = len(text)
        words = text.split()
        out_words = len(words)
        b = text.encode("utf-8")
        comp_ratio = len(gzip.compress(b)) / max(1, len(b))
        if len(words) >= 4:
            tri = list(zip(words, words[1:], words[2:]))
            rep_trigram = 1 - len(set(tri)) / len(tri)
        else:
            rep_trigram = 0.0
        return {
            "out_chars": out_chars,
            "out_words": out_words,
            "comp_ratio": comp_ratio,
            "rep_trigram": rep_trigram,
        }

    return image_features, text_features


@app.cell
def _(
    FEAT_CACHE,
    PROJECT_ROOT,
    image_features,
    pd,
    recompute,
    scored,
    text_features,
):
    if FEAT_CACHE.exists() and not recompute.value:
        features = pd.read_csv(FEAT_CACHE)
        feat_status = f"loaded cached features for {len(features)} crops"
    else:
        rows = []
        for r in scored.itertuples(index=False):
            f = {"custom_id": r.custom_id}
            f.update(image_features(PROJECT_ROOT / r.crop_path))
            f.update(text_features(r.ocr_text))
            rows.append(f)
        features = pd.DataFrame(rows)
        features["out_chars_per_ink"] = features["out_chars"] / (features["ink_pixels"] + 1)
        features["out_chars_per_area"] = features["out_chars"] / features["area"]
        features.to_csv(FEAT_CACHE, index=False)
        feat_status = f"computed + cached features for {len(features)} crops"
    return feat_status, features


@app.cell
def _(META_CSV, feat_status, features, mo, pd, scored):
    model_df = scored.merge(features, on="custom_id", how="inner", validate="one_to_one")

    # Free signals lifted straight from the Doubleword response body (see the
    # "Model confidence?" section below). Captured by an ad-hoc pass into
    # response_meta.csv; if it's absent we fall back to neutral defaults so
    # the notebook still runs.
    if META_CSV.exists():
        meta = pd.read_csv(META_CSV)
        model_df = model_df.merge(meta, on="custom_id", how="left")
        model_df["is_length_finish"] = (model_df["finish_reason"] == "length").astype(int)
        meta_status = "response metadata merged (is_length_finish, completion_tokens)"
    else:
        model_df["is_length_finish"] = 0
        model_df["completion_tokens"] = model_df["out_words"]  # rough stand-in
        meta_status = "no response_meta.csv — using neutral defaults for the API-derived features"

    mo.md(
        f"{feat_status} → merged table: {model_df.shape[0]} rows, "
        f"{model_df.shape[1]} cols. {meta_status}."
    )
    return (model_df,)


@app.cell
def _(mo):
    mo.md(
        """
        ## Label

        A row is labelled a hallucination if its SpACER exceeds the
        threshold below. At the strict end (SpACER > 1: output grossly
        longer/unrelated to GT) there are only ~20 positives — enough to
        eyeball, too few to train reliably. Loosening toward ~0.5 trades
        "pure hallucination" for "any gross failure" but gives the model
        enough positives to learn from. Watch the positive count and the
        per-region count as you move it.
        """
    )
    return


@app.cell
def _(mo):
    label_threshold = mo.ui.slider(
        start=0.3, stop=2.0, step=0.05, value=0.5, label="SpACER label threshold"
    )
    label_threshold
    return (label_threshold,)


@app.cell
def _(label_threshold, mo, model_df):
    _y = (model_df["spacer"] > label_threshold.value).astype(int)
    _grp = model_df["page_id"] + "_" + model_df["ssu_id"]
    _n_pos = int(_y.sum())
    _n_pos_grp = _grp[_y == 1].nunique()
    mo.md(
        f"**{_n_pos}** positives / {len(_y)} rows "
        f"({100 * _n_pos / len(_y):.1f}%), spanning **{_n_pos_grp}** distinct "
        f"regions. Baseline (always-negative) accuracy would be "
        f"{100 * (1 - _n_pos / len(_y)):.1f}% — which is why we score on "
        f"PR-AUC, not accuracy."
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Two random forests, grouped cross-validation

        - **Model A** — image + text features only.
        - **Model B** — same, plus the region class (`ssu_type`) one-hot
          encoded. `ssu_type` comes from the upstream parser, not the OCR
          model, so it's fair game at inference; this measures how much lift
          it adds.

        5-fold `GroupKFold` keyed on region, so all 12 DPI variants of a
        given crop stay together in one fold — otherwise near-duplicate rows
        leak between train and test and inflate the score. Reported numbers
        are on pooled out-of-fold predictions.
        """
    )
    return


@app.cell
def _(GroupKFold, RandomForestClassifier, np):
    # NB: `dpi` is deliberately excluded. It carries almost no signal for
    # true-collapse detection (removing it leaves PR-AUC unchanged at the
    # strict label), and what predictive power it has for the looser
    # "degradation" label is a dataset artifact — this corpus was built by
    # downsampling, so "low DPI = worse" is baked in and wouldn't transfer.
    # A detector meant to generalise to corpora where DPI isn't even a
    # controllable knob shouldn't lean on it. The raw pixel-size features
    # (width/height/area/ink_pixels/completion_tokens) are partial DPI
    # proxies too; the scale-invariant ratios (ink_ratio, shape_metric,
    # comp_ratio, rep_trigram, out_chars_per_ink/area) are the more portable
    # signals if you want to push generalisation further.
    BASE_FEATURES = [
        "width",
        "height",
        "area",
        "shape_metric",
        "ink_pixels",
        "ink_ratio",
        "mean_intensity",
        "std_intensity",
        "cc_count",
        "out_chars",
        "out_words",
        "comp_ratio",
        "rep_trigram",
        "out_chars_per_ink",
        "out_chars_per_area",
        "is_length_finish",
        "completion_tokens",
    ]

    def run_grouped_cv(X, y, groups, n_splits=5):
        """Return pooled out-of-fold probabilities + mean feature importance."""
        oof = np.zeros(len(y), dtype=float)
        importances = np.zeros(X.shape[1], dtype=float)
        gkf = GroupKFold(n_splits=n_splits)
        for tr, te in gkf.split(X, y, groups):
            clf = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=0,
                n_jobs=-1,
            )
            clf.fit(X.iloc[tr], y.iloc[tr])
            oof[te] = clf.predict_proba(X.iloc[te])[:, 1]
            importances += clf.feature_importances_
        return oof, importances / n_splits

    return BASE_FEATURES, run_grouped_cv


@app.cell
def _(BASE_FEATURES, label_threshold, model_df, pd, run_grouped_cv):
    y = (model_df["spacer"] > label_threshold.value).astype(int)
    groups = model_df["page_id"] + "_" + model_df["ssu_id"]

    X_a = model_df[BASE_FEATURES]
    ssu_dummies = pd.get_dummies(model_df["ssu_type"], prefix="ssu")
    X_b = pd.concat([X_a, ssu_dummies], axis=1)

    oof_a, imp_a = run_grouped_cv(X_a, y, groups)
    oof_b, imp_b = run_grouped_cv(X_b, y, groups)
    return X_a, X_b, groups, imp_a, imp_b, oof_a, oof_b, y


@app.cell
def _(
    average_precision_score,
    mo,
    oof_a,
    oof_b,
    pd,
    roc_auc_score,
    y,
):
    baseline_ap = y.mean()
    metrics = pd.DataFrame(
        [
            {
                "model": "A (image + text)",
                "PR-AUC": average_precision_score(y, oof_a),
                "ROC-AUC": roc_auc_score(y, oof_a),
            },
            {
                "model": "B (+ ssu_type)",
                "PR-AUC": average_precision_score(y, oof_b),
                "ROC-AUC": roc_auc_score(y, oof_b),
            },
            {
                "model": "baseline (random)",
                "PR-AUC": baseline_ap,
                "ROC-AUC": 0.5,
            },
        ]
    )
    mo.ui.table(metrics.round(4), page_size=5, selection=None)
    return


@app.cell
def _(oof_a, oof_b, plt, precision_recall_curve, y):
    fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
    for name, oof in [("A (image + text)", oof_a), ("B (+ ssu_type)", oof_b)]:
        prec, rec, _ = precision_recall_curve(y, oof)
        ax_pr.plot(rec, prec, label=name)
    ax_pr.axhline(y.mean(), ls="--", color="gray", label=f"baseline ({y.mean():.3f})")
    ax_pr.set_xlabel("recall")
    ax_pr.set_ylabel("precision")
    ax_pr.set_title("Precision-recall (pooled out-of-fold)")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend()
    ax_pr.grid(alpha=0.3)
    fig_pr.tight_layout()
    fig_pr
    return


@app.cell
def _(X_b, imp_b, plt):
    order = imp_b.argsort()
    fig_imp, ax_imp = plt.subplots(figsize=(7, 6))
    ax_imp.barh(range(len(order)), imp_b[order])
    ax_imp.set_yticks(range(len(order)))
    ax_imp.set_yticklabels([X_b.columns[i] for i in order])
    ax_imp.set_xlabel("mean Gini importance (model B)")
    ax_imp.set_title("Feature importance")
    fig_imp.tight_layout()
    fig_imp
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Operating point

        The detector is only half of a re-run loop; you also need to pick a
        threshold on the predicted probability. Because re-running is cheap,
        you'll usually want high recall (catch almost every collapse) and
        accept some false positives (harmless extra re-runs). Slide to see
        the confusion matrix for model B.
        """
    )
    return


@app.cell
def _(mo):
    decision_threshold = mo.ui.slider(
        start=0.05, stop=0.95, step=0.05, value=0.3, label="decision threshold (model B prob)"
    )
    decision_threshold
    return (decision_threshold,)


@app.cell
def _(confusion_matrix, decision_threshold, mo, oof_b, y):
    pred = (oof_b >= decision_threshold.value).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    mo.md(
        f"""
        At threshold **{decision_threshold.value:.2f}**:

        |               | predicted collapse | predicted ok |
        |---------------|-------------------:|-------------:|
        | **actual collapse** | {tp} (TP) | {fn} (FN) |
        | **actual ok**       | {fp} (FP) | {tn} (TN) |

        **Recall {recall:.2f}** (caught {tp}/{tp + fn} real collapses),
        **precision {precision:.2f}** ({fp} needless re-runs). At this
        threshold you'd re-run **{tp + fp}** of {len(y)} boxes.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Caveats

        - **This is a proof of concept, not a shipped detector.** With few
          positives at the strict label, PR-AUC has wide error bars — treat
          it as "is there signal here at all," which the feature importances
          answer more robustly than the exact score.
        - The label itself leans on SpACER > threshold, which conflates true
          hallucination with ordinary low-DPI degradation. If the intent is
          strictly "re-run the collapses," a stricter label (and possibly a
          repetition-only label built from `rep_trigram`/`comp_ratio`
          directly) is worth trying.
        - Trained and validated on this one title at these DPI levels. The
          learned thresholds (e.g. what `out_chars_per_ink` counts as
          "too much text") won't transfer blind to another corpus without
          re-fitting.
        - Self-consistency (re-run each crop 2-3× and flag disagreement)
          remains the more robust GT-free detector if you can afford the
          extra inference; this feature model is the cheap single-pass
          alternative.
        """
    )
    return


if __name__ == "__main__":
    app.run()
