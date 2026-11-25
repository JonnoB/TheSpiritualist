"""Estimate the CER of the 240 DPI dataset, three ways.

benchmark   The GT paragraph crops at the production setting (olmOCR, 240 DPI, T=1,
            k=5), run through the same repair as the dataset. OCR error only:
            these crops involve no segmentation.
calibrated  Crops binned by disagreement give each bin's edits and reference
            characters per output character, fitted on the crops above and applied
            to every production region (the method of grid_plots.py, section 6,
            with extra bins at the high end). Production disagreement is much higher
            than on these crops, so this leans on the top bins.
page check  Production text against GT for the same printed page, on words alone,
            because GT and production are different scans. It is the only figure
            that includes segmentation error. SpACER ignores word order. Page CER
            needs an order, and raw reading order differs from GT's enough to swamp
            it, so regions are first sorted by where their words fall in the GT.
            Fitted against log page disagreement (Theil-Sen, disagreement held to
            the range seen on these pages) and applied to every page. All 49 GT pages
            are from 1869-70.

Pages are matched on their text, one to one within each issue, by the overlap of
word trigrams: the nls_page_file_id in gt_file_date_mapping.csv points several
pages at the wrong page of the right issue. Tables are left out of the page check
because the GT never transcribed them.

The page check also scores the original NLS text layer of the same scans against
GT, so the two can be compared without any reading order.

Writes to data/production_240_frames/: calibration_crops.parquet, page_check.parquet,
cer_estimates.json, and page_est_cer into pages.parquet.

Usage:
    uv run scripts/pipeline/build_calibration_240.py [--workers 12]
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "pyarrow", "rapidfuzz", "scipy", "tqdm", "mote_error"]
#
# [tool.uv.sources]
# mote_error = { path = "/home/jbantu/mote_error", editable = true }
# ///

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from mote_error.ocr import spacer, text_to_counter
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment
from scipy.stats import theilslopes
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
from build_results import load_results  # noqa: E402
from loops import content_trigram_rate, is_loop  # noqa: E402
from normalise import normalise  # noqa: E402

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from build_ordered_text import read_nls_lines  # noqa: E402

OUT_DIR = PROJECT_ROOT / "data" / "production_240_frames"
GRID = PROJECT_ROOT / "output" / "ocr_batches"
K = 5
N_DRAWS = 20
BIN_QUANTILES = [0.25, 0.5, 0.75, 0.9, 0.97]
N_BOOT = 2000
EXCLUDED_LABELS = ["table"]
N_FOLDS = 10  # transfer test: as the cross-validation in grid_plots.py, section 6
N_REPEATS = 20


def spacer_errors(ref, pred) -> float:
    """SpACER's error count for one crop: SpACER times its GT length, so it adds up over crops."""
    return spacer(ref, pred) * sum(ref.values())


def score_crop(item: tuple) -> list[dict]:
    """Every draw of K samples for one crop, through the dataset's repair."""
    number, crop_id, page_id, gt, greedy, samples = item
    norm_gt = normalise(gt)
    texts = [s[0] for s in samples]
    norm = [normalise(t) for t in texts]
    counters = [text_to_counter(t) for t in norm]
    n = len(samples)
    p = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a != b:
                p[a, b] = spacer(counters[a], counters[b])
    bad = np.array([is_loop(t, c) for t, c in samples])
    edits = [Levenshtein.distance(norm_gt, t) for t in norm]
    ref = text_to_counter(norm_gt)
    sp = [spacer_errors(ref, c) for c in counters]
    g_norm = normalise(greedy[0])
    g_edits = Levenshtein.distance(norm_gt, g_norm)
    g_sp = spacer_errors(ref, text_to_counter(g_norm))
    flagged = is_loop(*greedy)

    rows = []
    for draw in range(N_DRAWS):
        idx = np.random.default_rng([draw, number]).permutation(n)[:K]
        sub = p[np.ix_(idx, idx)]
        kept_edits, kept_sp, kept_chars, failed = g_edits, g_sp, len(g_norm), False
        if flagged:
            clean = idx[[not bad[i] and bool(norm[i]) for i in idx]]
            if len(clean):
                best = clean[(p + p.T)[np.ix_(clean, clean)].sum(1).argmin()]
                kept_edits, kept_sp, kept_chars = edits[best], sp[best], len(norm[best])
            else:
                failed = True
                pool = [(bool(greedy[1]), content_trigram_rate(greedy[0]), g_edits, g_sp, len(g_norm))] + [
                    (bool(samples[i][1]), content_trigram_rate(texts[i]), edits[i], sp[i], len(norm[i]))
                    for i in idx if norm[i]
                ]
                _, _, kept_edits, kept_sp, kept_chars = min(pool, key=lambda c: c[:2])
        rows.append({
            "crop_id": crop_id, "page_id": page_id, "draw": draw,
            "disagreement": float(sub.sum() / (K * (K - 1))),
            "flagged": flagged, "repair_failed": failed,
            "edits": kept_edits, "spacer_errors": kept_sp, "kept_chars": kept_chars, "gt_chars": len(norm_gt),
        })
    return rows


def build_crops(workers: int) -> pd.DataFrame:
    manifest = pd.read_csv(PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv")
    manifest = manifest[manifest.dpi == 240]
    base = lambda c: re.sub(r"__s\d+$", "", c)  # noqa: E731
    greedy = {base(c): r for c, r in load_results(GRID / "sc_olmocr_240_t0" / "raw").items() if r["ocr_text"] is not None}
    samples: dict = {}
    for c, r in load_results(GRID / "sc_olmocr_240_t1" / "raw").items():
        if r["ocr_text"] is not None:
            samples.setdefault(base(c), []).append((c, r["ocr_text"], r["finish_reason"] == "length"))

    items = []
    for i, row in enumerate(manifest.itertuples()):
        s, g = samples.get(row.custom_id, []), greedy.get(row.custom_id)
        if g is None or len(s) < 20:
            continue
        items.append((i, row.custom_id, row.page_id, row.gt_text,
                      (g["ocr_text"], g["finish_reason"] == "length"), [x[1:] for x in sorted(s)]))
    print(f"GT crops scored: {len(items)} of {len(manifest)}")
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in tqdm(ex.map(score_crop, items, chunksize=16), total=len(items), desc="GT crops") for r in rs]
    return pd.DataFrame(rows)


def trigrams(text: str) -> set:
    w = text.split()
    return set(zip(w, w[1:], w[2:]))


def match_pages(gt_text: dict, gt_issue: dict, final: pd.DataFrame) -> pd.DataFrame:
    """Assign each GT page to a production page of its issue by word-trigram overlap."""
    rows = []
    for issue, gt_pages in pd.Series(gt_issue).groupby(lambda p: gt_issue[p]):
        gps = list(gt_pages.index)
        cand = final[final.issue_folder == str(issue)]
        pids = sorted(cand.page_id.unique())
        prod = {p: trigrams(normalise(" ".join(g.text))) for p, g in cand.groupby("page_id")}
        gts = {g: trigrams(gt_text[g]) for g in gps}
        overlap = np.array([[len(gts[g] & prod[p]) / max(1, len(gts[g])) for p in pids] for g in gps])
        r, c = linear_sum_assignment(-overlap)
        for i, j in zip(r, c):
            others = np.delete(overlap[i], j)
            rows.append({"gt_page": gps[i], "page_id": pids[j], "overlap": float(overlap[i, j]),
                         "next_best_overlap": float(others.max()) if len(others) else 0.0})
    return pd.DataFrame(rows)


def in_gt_order(regions: list[str], gt: str) -> list[str]:
    """Sort region texts by the median GT position of their word trigrams.

    A region sharing no trigram with the GT stays after the region before it.
    """
    words = gt.split()
    where: dict = {}
    for i, t in enumerate(zip(words, words[1:], words[2:])):
        where.setdefault(t, []).append(i)
    keyed, last = [], 0.0
    for n, text in enumerate(regions):
        w = text.split()
        hits = [i for t in zip(w, w[1:], w[2:]) for i in where.get(t, [])]
        last = float(np.median(hits)) if hits else last
        keyed.append((last, n, text))
    return [k[2] for k in sorted(keyed)]


def build_page_check(final: pd.DataFrame) -> pd.DataFrame:
    manifest = pd.read_csv(PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv")
    manifest = manifest[manifest.dpi == 240]
    gt_text = {p: normalise(" ".join(g.gt_text.astype(str))) for p, g in manifest.groupby("page_id", sort=False)}
    mapping = pd.read_csv(PROJECT_ROOT / "data" / "gt_file_date_mapping.csv")
    mapping = mapping[mapping.has_gt_annotations].assign(gt_page=lambda d: d.filename.str.replace(".jpg", ""))
    mapping = mapping[mapping.gt_page.isin(gt_text)]
    pairs = match_pages(gt_text, dict(zip(mapping.gt_page, mapping.nls_folder)), final)
    mapped = dict(zip(mapping.gt_page, mapping.nls_page_file_id.astype(str)))

    bench = pd.read_parquet(PROJECT_ROOT / "data" / "benchmark_spacer" / "results_pred_ocr.parquet")
    bench = bench[~bench.label.isin(EXCLUDED_LABELS)]
    prod = final[~final.label.isin(EXCLUDED_LABELS)]

    rows = []
    for r in pairs.itertuples():
        gt = gt_text[r.gt_page]
        ref = text_to_counter(gt)
        p = prod[prod.page_id == r.page_id].sort_values("read_order")
        b = bench[bench.page_id == r.gt_page].sort_values("read_order")
        kept = normalise(" ".join(p.text))
        # The original NLS text layer for the same scan. Lines are joined with
        # newlines so that normalise rejoins words hyphenated at a line break.
        folder = int(final.loc[final.page_id == r.page_id, "issue_folder"].iloc[0])
        nls = normalise("\n".join(line[3] for line in read_nls_lines(folder, r.page_id)[0]))
        greedy_regions = [normalise(t) for t in p.greedy_text.fillna(p.text)]
        greedy = normalise(" ".join(p.greedy_text.fillna(p.text)))
        mask = normalise(" ".join(b.ocr_text.fillna("")))
        rows.append({
            "gt_page": r.gt_page, "page_id": r.page_id, "overlap": r.overlap, "next_best_overlap": r.next_best_overlap,
            "mapping_agrees": mapped[r.gt_page] == r.page_id,
            "gt_chars": len(gt), "kept_chars": len(kept), "nls_chars": len(nls),
            "spacer": spacer(ref, text_to_counter(kept)),
            "nls_spacer": spacer(ref, text_to_counter(nls)),
            "cer_raw_order": Levenshtein.distance(gt, kept) / len(gt),
            "cer": Levenshtein.distance(gt, " ".join(in_gt_order([normalise(t) for t in p.text], gt))) / len(gt),
            "greedy_spacer": spacer(ref, text_to_counter(greedy)),
            # The same page CER before loop repair, to show what the repair is worth.
            "greedy_cer": Levenshtein.distance(gt, " ".join(in_gt_order(greedy_regions, gt))) / len(gt),
            "mask_greedy_spacer": spacer(ref, text_to_counter(mask)),
            "mask_greedy_cer": Levenshtein.distance(gt, " ".join(in_gt_order([normalise(t) for t in b.ocr_text.fillna("")], gt))) / len(gt),
            "any_loop": bool(p.flagged.any()) or any(is_loop(t or "", f == "length") for t, f in zip(b.ocr_text, b.finish_reason)),
            "page_disagreement": float(np.average(p.disagreement, weights=p.norm_chars)) if p.norm_chars.sum() else np.nan,
            "gt_text": gt, "kept_text": kept, "nls_text": nls,
        })
    return pd.DataFrame(rows)


def fit_bins(crops: pd.DataFrame, edges: np.ndarray, err: str = "edits") -> pd.DataFrame:
    """Errors and reference characters per output character in each disagreement bin.

    `err` is `edits` for CER or `spacer_errors` for SpACER.
    """
    cols = [err, "gt_chars", "kept_chars"]
    s = crops.groupby(np.digitize(crops.disagreement, edges))[cols].sum()
    s = s.reindex(range(len(edges) + 1))
    total = crops[cols].sum()
    return s.fillna(total).div(s.kept_chars.fillna(total.kept_chars), axis=0).rename(columns={err: "errors"})


def apply_bins(rates: pd.DataFrame, bins: np.ndarray, chars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rates.errors.to_numpy()[bins] * chars, rates.gt_chars.to_numpy()[bins] * chars


def transfer_test(crops: pd.DataFrame, final: pd.DataFrame, check: pd.DataFrame, err: str = "edits") -> pd.DataFrame:
    """Does the calibration transfer from GT crops to production regions?

    The cross-validation of grid_plots.py (section 6), with one change: the held-out
    pages are predicted from their production regions, cut with the real masks, not
    from their GT crops. Each repeat draws one sample set per GT crop and splits the
    49 pages into folds. Bins are fitted on the training pages' GT crops with the
    corpus rule; each held-out page's production regions (tables excluded, as in the
    measured page CER) are predicted from their disagreement and output length.
    The constant baseline predicts every page the training pages' pooled error.
    `err` is `edits` for CER or `spacer_errors` for SpACER; both use the same folds.

    Returns one row per repeat and held-out page.
    """
    rng = np.random.default_rng(1)
    prod = final[final.page_id.isin(check.page_id) & ~final.label.isin(EXCLUDED_LABELS)]
    gt_page_of = dict(zip(check.page_id, check.gt_page))
    prod = prod.assign(gt_page=prod.page_id.map(gt_page_of))
    pages = check.gt_page.to_numpy()
    rows = []
    for repeat in range(N_REPEATS):
        drawn = crops[crops.draw == rng.integers(crops.draw.max() + 1)]
        fold = dict(zip(rng.permutation(pages), np.arange(len(pages)) % N_FOLDS))
        for f in range(N_FOLDS):
            test_pages = [p for p in pages if fold[p] == f]
            train = drawn[~drawn.page_id.isin(test_pages)]
            edges = np.unique(np.quantile(train.disagreement, BIN_QUANTILES))
            edges = edges[edges > 0]
            rates = fit_bins(train, edges, err)
            total = train[[err, "gt_chars"]].sum()
            for gt_page in test_pages:
                regions = prod[prod.gt_page == gt_page]
                e, r = apply_bins(rates, np.digitize(regions.disagreement, edges), regions.norm_chars.to_numpy())
                rows.append({
                    "repeat": repeat, "gt_page": gt_page, "predicted_errors": e.sum(), "predicted_ref": r.sum(),
                    "constant": total[err] / total.gt_chars,
                })
    return pd.DataFrame(rows)


def summarise_transfer(transfer: pd.DataFrame, check: pd.DataFrame, measured_col: str, seed: int) -> tuple[dict, pd.Series, pd.Series]:
    """Held-out prediction against the measured page error: pooled, median, ranking and
    mean absolute error against the constant baseline. Returns the summary and the
    per-page predicted and constant values, held-out predictions pooled over repeats."""
    held = transfer.groupby("gt_page")[["predicted_errors", "predicted_ref"]].sum()
    predicted = check.gt_page.map(held.predicted_errors / held.predicted_ref)
    constant = check.gt_page.map(transfer.groupby("gt_page").constant.mean())
    measured = check.set_index("gt_page")[measured_col]
    gt_len = check.set_index("gt_page").gt_chars
    per_repeat = transfer.groupby("repeat").apply(
        lambda d: pd.Series({
            "predicted": d.predicted_errors.sum() / d.predicted_ref.sum(),
            "measured": float((measured[d.gt_page] * gt_len[d.gt_page]).sum() / gt_len[d.gt_page].sum()),
        }),
        include_groups=False,
    )
    mae = (predicted - check[measured_col]).abs()
    mae_constant = (constant - check[measured_col]).abs()
    rng = np.random.default_rng(seed)  # own generator, so the other intervals are unchanged
    reduction = [
        1 - mae.iloc[i].mean() / mae_constant.iloc[i].mean()
        for i in (rng.integers(len(check), size=len(check)) for _ in range(N_BOOT))
    ]
    summary = {
        "pages": len(check),
        "folds": N_FOLDS,
        "repeats": N_REPEATS,
        "predicted": float(per_repeat.predicted.mean()),
        "predicted_interval": interval(per_repeat.predicted),
        "measured": float(per_repeat.measured.mean()),
        "median_page_predicted": float(predicted.median()),
        "median_page_measured": float(check[measured_col].median()),
        "spearman_page": float(pd.concat([predicted, check[measured_col]], axis=1).corr("spearman").iloc[0, 1]),
        "mae": float(mae.mean()),
        "mae_constant": float(mae_constant.mean()),
        "error_reduction": float(1 - mae.mean() / mae_constant.mean()),
        "error_reduction_interval": interval(reduction),
    }
    return summary, predicted, constant


def spacer_cancellation(check: pd.DataFrame) -> dict:
    """How much lower page SpACER is than the sum of its crops' SpACER errors.

    The calibration adds up per-crop SpACER errors (micro); the measured page SpACER
    is computed on the whole page (macro), where an insertion in one crop can cancel
    a deletion in another. Measured on the GT crops' greedy output, on pages where
    no crop hit the token cap, so the two are the same text scored two ways.
    """
    manifest = pd.read_csv(PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv")
    manifest = manifest[manifest.dpi == 240]
    greedy = {re.sub(r"__s\d+$", "", c): r for c, r in load_results(GRID / "sc_olmocr_240_t0" / "raw").items()}
    micro_err = macro_err = ref_chars = 0.0
    pages = 0
    for page_id, g in manifest.groupby("page_id"):
        outs = [greedy.get(c) for c in g.custom_id]
        if page_id not in set(check.gt_page) or any(o is None or o["finish_reason"] == "length" for o in outs):
            continue
        gts = [normalise(t) for t in g.gt_text.astype(str)]
        preds = [normalise(o["ocr_text"] or "") for o in outs]
        micro_err += sum(spacer_errors(text_to_counter(a), text_to_counter(b)) for a, b in zip(gts, preds))
        page_ref = text_to_counter(" ".join(gts))
        macro_err += spacer_errors(page_ref, text_to_counter(" ".join(preds)))
        ref_chars += sum(page_ref.values())
        pages += 1
    return {
        "pages": pages,
        "micro_spacer": micro_err / ref_chars,
        "macro_spacer": macro_err / ref_chars,
        "macro_over_micro": macro_err / micro_err,
    }


def interval(values) -> list[float]:
    return [float(v) for v in np.nanquantile(values, [0.025, 0.975])]


def page_resamples(ids, rng):
    return [rng.choice(ids, len(ids)) for _ in range(N_BOOT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    final = pd.read_parquet(OUT_DIR / "final_dataset.parquet")
    pages = pd.read_parquet(OUT_DIR / "pages.parquet").drop(columns="page_est_cer", errors="ignore")
    crops = build_crops(args.workers)
    crops.to_parquet(OUT_DIR / "calibration_crops.parquet", index=False)
    check = build_page_check(final)
    check.to_parquet(OUT_DIR / "page_check.parquet", index=False)

    # Benchmark: pooled over crops, draws averaged, resampling pages.
    per_page = crops.groupby("page_id")[["edits", "gt_chars"]].sum()
    gt_pages = per_page.index.to_numpy()
    boots = page_resamples(gt_pages, rng)
    pooled = lambda ids: per_page.loc[ids].edits.sum() / per_page.loc[ids].gt_chars.sum()  # noqa: E731
    page_cer = per_page.edits / per_page.gt_chars

    # Calibrated: bin edges fixed; rates refitted on each page resample.
    edges = np.unique(np.quantile(crops.disagreement, BIN_QUANTILES))
    edges = edges[edges > 0]  # at least a quarter of crops have zero disagreement
    bins = np.digitize(final.disagreement, edges)
    chars = final.norm_chars.to_numpy()

    def corpus(rates, mask=slice(None)):
        e, r = apply_bins(rates, bins[mask], chars[mask])
        return e.sum() / r.sum()

    rates = fit_bins(crops, edges)
    rates_spacer = fit_bins(crops, edges, "spacer_errors")
    by_page = {p: g for p, g in crops.groupby("page_id")}
    text_only = (final.label == "text").to_numpy()
    no_tables = ~final.label.isin(EXCLUDED_LABELS).to_numpy()
    boot = []
    for ids in tqdm(boots, desc="Bootstrap"):
        resample = pd.concat([by_page[p] for p in ids])
        f, fs = fit_bins(resample, edges), fit_bins(resample, edges, "spacer_errors")
        boot.append([corpus(f), corpus(f, text_only), corpus(f, no_tables), corpus(fs), corpus(fs, no_tables)])
    boot = np.array(boot)
    e, r = apply_bins(rates, bins, chars)
    est = pd.DataFrame({"page_id": final.page_id, "e": e, "r": r}).groupby("page_id").sum()
    pages["page_est_cer"] = pages.page_id.map(est.e / est.r)
    pages.to_parquet(OUT_DIR / "pages.parquet", index=False)

    # Transfer test: calibration fitted on GT crops, applied to production regions,
    # for CER (regions in GT order) and for SpACER (no order).
    transfer_cer, check["transfer_predicted_cer"], check["transfer_constant_cer"] = summarise_transfer(
        transfer_test(crops, final, check, "edits"), check, "cer", seed=2
    )
    transfer_spacer, check["transfer_predicted_spacer"], check["transfer_constant_spacer"] = summarise_transfer(
        transfer_test(crops, final, check, "spacer_errors"), check, "spacer", seed=3
    )
    check.to_parquet(OUT_DIR / "page_check.parquet", index=False)

    # Page check: measured, and fitted against page disagreement.
    c = check.dropna(subset=["page_disagreement"])
    weights = pages.set_index("page_id").norm_chars
    dis = pages.set_index("page_id").page_disagreement

    def project(d, col):
        slope, intercept = theilslopes(d[col], np.log(d.page_disagreement))[:2]
        held = dis.clip(c.page_disagreement.min(), c.page_disagreement.max())
        pred = np.clip(intercept + slope * np.log(held), 0, None)
        return float((pred * weights).sum() / weights[pred.notna()].sum())

    def measured(d, col):
        return float((d[col] * d.gt_chars).sum() / d.gt_chars.sum())

    samples = [c.iloc[rng.integers(len(c), size=len(c))] for _ in range(N_BOOT)]
    check_samples = [check.iloc[rng.integers(len(check), size=len(check))] for _ in range(N_BOOT)]
    clean = check[~check.any_loop]
    estimates = {
        "benchmark": {
            "pooled_cer": float(pooled(gt_pages)),
            "interval": interval([pooled(ids) for ids in boots]),
            "mean_page_cer": float(page_cer.mean()),
            "median_page_cer": float(page_cer.median()),
            "crops": int(crops.crop_id.nunique()),
            "flagged_crops": int(crops.drop_duplicates("crop_id").flagged.sum()),
            "pages": len(gt_pages),
        },
        "calibrated": {
            "corpus_cer": float(corpus(rates)),
            "interval": interval(boot[:, 0]),
            "text_regions_cer": float(corpus(rates, text_only)),
            "text_regions_interval": interval(boot[:, 1]),
            "excluding_tables_cer": float(corpus(rates, no_tables)),
            "excluding_tables_interval": interval(boot[:, 2]),
            "corpus_spacer": float(corpus(rates_spacer)),
            "spacer_interval": interval(boot[:, 3]),
            "excluding_tables_spacer": float(corpus(rates_spacer, no_tables)),
            "excluding_tables_spacer_interval": interval(boot[:, 4]),
            "bin_edges": [float(x) for x in edges],
            "bins": pd.DataFrame({
                "gt_crop_share": crops.groupby(np.digitize(crops.disagreement, edges)).size().reindex(range(len(edges) + 1)) / len(crops),
                "production_region_share": pd.Series(bins).value_counts().reindex(range(len(edges) + 1)).fillna(0) / len(final),
                "production_char_share": pd.Series(chars).groupby(bins).sum().reindex(range(len(edges) + 1)).fillna(0) / chars.sum(),
                "cer": rates.errors / rates.gt_chars,
                "spacer": rates_spacer.errors / rates_spacer.gt_chars,
            }).reset_index(names="bin").to_dict("records"),
        },
        "page_check": {
            "pages": len(check),
            "mapping_disagreements": int((~check.mapping_agrees).sum()),
            "median_overlap": float(check.overlap.median()),
            "lowest_overlap": float(check.overlap.min()),
            "measured_spacer": measured(c, "spacer"),
            "measured_spacer_interval": interval([measured(s, "spacer") for s in samples]),
            "measured_cer": measured(c, "cer"),
            "measured_cer_interval": interval([measured(s, "cer") for s in samples]),
            "median_page_spacer": float(c.spacer.median()),
            "median_page_cer": float(c.cer.median()),
            "measured_cer_raw_order": measured(c, "cer_raw_order"),
            "spearman_disagreement_spacer": float(c[["page_disagreement", "spacer"]].corr("spearman").iloc[0, 1]),
            "spearman_disagreement_cer": float(c[["page_disagreement", "cer"]].corr("spearman").iloc[0, 1]),
            "projected_spacer": project(c, "spacer"),
            "projected_spacer_interval": interval([project(s, "spacer") for s in samples]),
            "projected_cer": project(c, "cer"),
            "projected_cer_interval": interval([project(s, "cer") for s in samples]),
            "gt_pages_median_disagreement": float(c.page_disagreement.median()),
            "corpus_pages_median_disagreement": float(dis.median()),
        },
        "original_ocr": {
            "pages": len(check),
            "nls_spacer": measured(check, "nls_spacer"),
            "nls_spacer_interval": interval([measured(s, "nls_spacer") for s in check_samples]),
            "spacer": measured(check, "spacer"),
            "spacer_interval": interval([measured(s, "spacer") for s in check_samples]),
            "ratio_interval": interval([measured(s, "nls_spacer") / measured(s, "spacer") for s in check_samples]),
            "new_better_on": int((check.spacer < check.nls_spacer).sum()),
        },
        "transfer_cer": transfer_cer,
        "transfer_spacer": transfer_spacer,
        "spacer_cancellation": spacer_cancellation(check),
        "mask_vs_box": {
            "pages_without_loops": len(clean),
            "box_median": float(clean.greedy_spacer.median()),
            "box_mean": float(clean.greedy_spacer.mean()),
            "mask_median": float(clean.mask_greedy_spacer.median()),
            "mask_mean": float(clean.mask_greedy_spacer.mean()),
            "box_worse_on": int((clean.greedy_spacer > clean.mask_greedy_spacer).sum()),
        },
    }
    (OUT_DIR / "cer_estimates.json").write_text(json.dumps(estimates, indent=2))
    print(json.dumps(estimates, indent=2))


if __name__ == "__main__":
    main()
