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

Writes to data/production_240/: calibration_crops.parquet, page_check.parquet,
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

OUT_DIR = PROJECT_ROOT / "data" / "production_240"
GRID = PROJECT_ROOT / "output" / "ocr_batches"
K = 5
N_DRAWS = 20
BIN_QUANTILES = [0.25, 0.5, 0.75, 0.9, 0.97]
N_BOOT = 2000
EXCLUDED_LABELS = ["table"]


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
    g_norm = normalise(greedy[0])
    g_edits = Levenshtein.distance(norm_gt, g_norm)
    flagged = is_loop(*greedy)

    rows = []
    for draw in range(N_DRAWS):
        idx = np.random.default_rng([draw, number]).permutation(n)[:K]
        sub = p[np.ix_(idx, idx)]
        kept_edits, kept_chars, failed = g_edits, len(g_norm), False
        if flagged:
            clean = idx[[not bad[i] and bool(norm[i]) for i in idx]]
            if len(clean):
                best = clean[(p + p.T)[np.ix_(clean, clean)].sum(1).argmin()]
                kept_edits, kept_chars = edits[best], len(norm[best])
            else:
                failed = True
                pool = [(bool(greedy[1]), content_trigram_rate(greedy[0]), g_edits, len(g_norm))] + [
                    (bool(samples[i][1]), content_trigram_rate(texts[i]), edits[i], len(norm[i])) for i in idx if norm[i]
                ]
                _, _, kept_edits, kept_chars = min(pool, key=lambda c: c[:2])
        rows.append({
            "crop_id": crop_id, "page_id": page_id, "draw": draw,
            "disagreement": float(sub.sum() / (K * (K - 1))),
            "flagged": flagged, "repair_failed": failed,
            "edits": kept_edits, "kept_chars": kept_chars, "gt_chars": len(norm_gt),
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
        greedy = normalise(" ".join(p.greedy_text.fillna(p.text)))
        mask = normalise(" ".join(b.ocr_text.fillna("")))
        rows.append({
            "gt_page": r.gt_page, "page_id": r.page_id, "overlap": r.overlap, "next_best_overlap": r.next_best_overlap,
            "mapping_agrees": mapped[r.gt_page] == r.page_id,
            "gt_chars": len(gt), "kept_chars": len(kept),
            "spacer": spacer(ref, text_to_counter(kept)),
            "cer_raw_order": Levenshtein.distance(gt, kept) / len(gt),
            "cer": Levenshtein.distance(gt, " ".join(in_gt_order([normalise(t) for t in p.text], gt))) / len(gt),
            "greedy_spacer": spacer(ref, text_to_counter(greedy)),
            "mask_greedy_spacer": spacer(ref, text_to_counter(mask)),
            "any_loop": bool(p.flagged.any()) or any(is_loop(t or "", f == "length") for t, f in zip(b.ocr_text, b.finish_reason)),
            "page_disagreement": float(np.average(p.disagreement, weights=p.norm_chars)) if p.norm_chars.sum() else np.nan,
        })
    return pd.DataFrame(rows)


def fit_bins(crops: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    """Edits and reference characters per output character in each disagreement bin."""
    s = crops.groupby(np.digitize(crops.disagreement, edges))[["edits", "gt_chars", "kept_chars"]].sum()
    s = s.reindex(range(len(edges) + 1))
    total = crops[["edits", "gt_chars", "kept_chars"]].sum()
    return s.fillna(total).div(s.kept_chars.fillna(total.kept_chars), axis=0)


def apply_bins(rates: pd.DataFrame, bins: np.ndarray, chars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rates.edits.to_numpy()[bins] * chars, rates.gt_chars.to_numpy()[bins] * chars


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
    by_page = {p: g for p, g in crops.groupby("page_id")}
    text_only = (final.label == "text").to_numpy()
    no_tables = ~final.label.isin(EXCLUDED_LABELS).to_numpy()
    boot = np.array([
        [corpus(f), corpus(f, text_only), corpus(f, no_tables)]
        for f in (fit_bins(pd.concat([by_page[p] for p in ids]), edges) for ids in tqdm(boots, desc="Bootstrap"))
    ])
    e, r = apply_bins(rates, bins, chars)
    est = pd.DataFrame({"page_id": final.page_id, "e": e, "r": r}).groupby("page_id").sum()
    pages["page_est_cer"] = pages.page_id.map(est.e / est.r)
    pages.to_parquet(OUT_DIR / "pages.parquet", index=False)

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
            "bin_edges": [float(x) for x in edges],
            "bins": pd.DataFrame({
                "gt_crop_share": crops.groupby(np.digitize(crops.disagreement, edges)).size().reindex(range(len(edges) + 1)) / len(crops),
                "production_region_share": pd.Series(bins).value_counts().reindex(range(len(edges) + 1)).fillna(0) / len(final),
                "production_char_share": pd.Series(chars).groupby(bins).sum().reindex(range(len(edges) + 1)).fillna(0) / chars.sum(),
                "cer": rates.edits / rates.gt_chars,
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
