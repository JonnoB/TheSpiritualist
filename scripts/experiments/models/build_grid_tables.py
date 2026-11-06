"""Turn the sampling grid's raw outputs into tidy tables for plotting.

Input: every finished grid stage (output/ocr_batches/sc_<preset>_<dpi>_t<T>, see
run_grid.py), scored against the GT paragraph crops (data/gt_paragraphs/manifest.csv).

Output, in data/analysis/grid/ -- four tables at four grains:

  table          one row per                                   answers
  -------------  --------------------------------------------  ------------------------------------
  outputs        OCR output (model, dpi, temp, crop, sample)   how good is each single output?
  pages_single   page x sample: one decoding pass               error of one pass at T, per page
  strategies     page x strategy x k x draw                     error of medoid / repair strategies
  disagreement   crop x k x draw                                does sample disagreement track error?

Every column of every table is defined in COLUMNS below; the same definitions
are written to build_info.json beside the tables. Error columns are named
<level>_<metric>: level `crop` or `page`, metric `spacer` or `cer`.

Scoring. Both sides are normalised with scripts/pipeline/normalise.py.
  SpACER  mote_error.ocr.spacer on character Counters. Page SpACER sums the
          page's crop Counters first (mote_error's page-level SpACER).
  CER     Levenshtein distance / reference characters (rapidfuzz, as in
          notebooks/reading_order_cer.py). Page CER sums the page's crop edit
          distances and reference characters.
Ground truth is only used to score, never to choose an output.

Terms.
  sample   one of the k=20 outputs requested per crop at T > 0 (greedy has one).
  draw     one random subset of k of a crop's 20 samples; k = 20 uses all of
           them, so it has a single draw. Repeated draws show the spread due to
           which samples happened to be drawn.
  medoid   the sample with the lowest summed SpACER to the other k-1, in both
           directions (SpACER normalises by its reference).
  CER medoid  the same, with CER between samples in place of SpACER. Chosen from
           the same draw of k samples, so the two medoids differ only by metric.
  flagged  an output trips the GT-free loop rule: trigram repetition > tau, or
           the token cap was hit. TAU is the threshold fixed before the grid;
           the repair strategy is also built for every tau in TAUS.
  zrep     excess compressibility, the zlib rule's score (after the compression
           ratio filter of the LightOnOCR paper). Compressibility is
           1 - zlib-compressed bytes / bytes of the normalised text; it rises with
           length, so zrep subtracts that of clean text of the same length: a
           quadratic in log(1 + characters) fitted to the normalised GT crops.
           The GT fixes this one reference curve only; no output is chosen by it.
  strategy all_medoid: every crop sampled k times at T, keep the medoid.
           all_medoid_cer: as all_medoid, keeping the CER medoid.
           repair: greedy; a crop flagged by the rule is resampled at T one
           sample at a time until a sample is not flagged, at most
           MAX_RESAMPLES times. If every one is flagged, the least repetitive
           (uncapped first) is kept. Built for both rules: trigram (crep, every
           tau in TAUS) and zlib (zrep, every tau in ZTAUS).
           Three strategies replace only the crops flagged by the trigram rule at
           TAU, each choosing from the same pool of k samples at T (POOL_DRAWS
           draws, more than N_DRAWS because a few huge loops make the mean noisy):
           repair_pool: the first sample not flagged, as repair.
           clean_medoid: drop the flagged samples, keep the medoid of the rest.
           flagged_medoid: keep the medoid of all k, flagged or not.
           With no unflagged sample, repair_pool and clean_medoid keep the least
           repetitive (uncapped first).

Coverage. A stage is read only once all its batches have finished; until then
that temperature is absent for that model and DPI. A crop missing any sample (a
failed request not yet retried) is dropped from every table for that model and
DPI, so greedy and sampled scores cover the same crops; counts are printed and
recorded in build_info.json.

Caching. Each model x DPI is built separately into data/analysis/grid/parts/
with a fingerprint of everything it depends on (its stages' raw files, the
settings, the normalisation, the manifest and this script). A re-run rebuilds
only parts whose fingerprint changed, then reassembles the four tables.

Usage:
    uv run scripts/experiments/models/build_grid_tables.py [--workers 8] [--force]
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "pyarrow", "rapidfuzz", "tqdm", "mote_error"]
#
# [tool.uv.sources]
# mote_error = { path = "/home/jbantu/mote_error", editable = true }
# ///

import argparse
import hashlib
import json
import re
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from mote_error.ocr import spacer, text_to_counter
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
from build_results import load_results  # noqa: E402
from features import gt_free_feats  # noqa: E402
from normalise import NORMALISATION, normalise  # noqa: E402

OCR_ROOT = PROJECT_ROOT / "output" / "ocr_batches"
CROPS_MANIFEST = PROJECT_ROOT / "data" / "gt_paragraphs" / "manifest.csv"
OUT_DIR = PROJECT_ROOT / "data" / "analysis" / "grid"

PRESET_NAMES = {"olmocr": "olmOCR-2", "lightonocr": "LightOnOCR-2", "deepseek-ocr": "DeepSeek-OCR-2"}
STAGE = re.compile(r"^sc_(?!pilot_)(?P<preset>[a-z-]+)_(?P<dpi>\d+)_t(?P<temp>[\d.]+)$")
TAU = 0.3  # repetition threshold of the GT-free loop flag, fixed before the grid
TAUS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # repair sweep; 1.0 = token cap only
ZTAUS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 1.0]  # zlib repair sweep; 1.0 = token cap only
MAX_RESAMPLES = 5  # cap on samples drawn for one flagged crop in the repair strategy
KS = [1, 2, 3, 5, 10, 15, 20]
N_DRAWS = 10
POOL_KS = [3, 5, 10, 20]  # pool sizes of the flagged-crop strategies
POOL_DRAWS = 100

_KEYS = {
    "model": "OCR model",
    "dpi": "crop resolution in dots per inch",
    "temp": "sampling temperature; 0 = greedy",
}
COLUMNS = {
    "outputs": {
        **_KEYS,
        "crop_id": "GT paragraph crop at this DPI (manifest custom_id)",
        "page_id": "page the crop belongs to",
        "sample": "sample index, 0-19 (greedy: 0)",
        "crop_spacer": "SpACER of this output against the crop's GT",
        "crop_cer": "CER of this output against the crop's GT",
        "crep": "trigram repetition of the raw output (the trigram rule's score)",
        "zrep": "excess compressibility of the normalised output over clean text of its length (the zlib rule's score)",
        "capped": "output stopped at the token cap",
        "out_chars": "normalised output characters",
        "gt_chars": "normalised GT characters",
    },
    "pages_single": {
        **_KEYS,
        "sample": "every crop on the page uses this sample index (greedy: 0)",
        "page_id": "page",
        "page_spacer": "page SpACER of this single pass",
        "page_cer": "page CER of this single pass",
        "gt_chars": "normalised GT characters on the page",
    },
    "strategies": {
        **_KEYS,
        "k": "all_medoid(_cer): samples per crop; repair: MAX_RESAMPLES, the cap on samples per flagged crop; "
             "repair_pool, clean_medoid, flagged_medoid: samples in a flagged crop's pool",
        "draw": "which random subset of k samples (0 when k = 20); repair: which random sample order",
        "strategy": "all_medoid (every crop resampled, SpACER medoid), all_medoid_cer (same draws, CER medoid), "
                    "repair (flagged crops resampled until not flagged), or for flagged crops, from one pool of k "
                    "samples: repair_pool (first unflagged), clean_medoid (medoid of the unflagged), "
                    "flagged_medoid (medoid of all k)",
        "rule": "loop rule, trigram (crep) or zlib (zrep); None for all_medoid(_cer)",
        "tau": "threshold of the loop rule, for both the greedy flag and accepting a sample; NaN for all_medoid(_cer)",
        "calls_per_crop": "OCR requests per crop if samples are drawn on demand: k for all_medoid(_cer); "
                          "1 + samples drawn per crop otherwise",
        "exhausted": "share of crops whose kept sample is flagged; NaN for all_medoid(_cer)",
        "page_id": "page",
        "page_spacer": "page SpACER of the strategy's chosen outputs",
        "page_cer": "page CER of the strategy's chosen outputs",
        "gt_chars": "normalised GT characters on the page",
    },
    "disagreement": {
        **_KEYS,
        "k": "samples compared (2-20)",
        "draw": "which random subset of k samples (0 when k = 20)",
        "crop_id": "GT paragraph crop at this DPI",
        "page_id": "page the crop belongs to",
        "disagreement": "mean pairwise SpACER among the k samples, both directions; needs no GT",
        "disagreement_cer": "mean pairwise CER among the k samples, both directions; needs no GT",
        "medoid_crop_spacer": "SpACER of the medoid of the k samples",
        "medoid_crop_cer": "CER of the medoid of the k samples",
        "cer_medoid_crop_spacer": "SpACER of the CER medoid of the k samples",
        "cer_medoid_crop_cer": "CER of the CER medoid of the k samples",
        "greedy_crop_spacer": "SpACER of the crop's greedy output",
        "greedy_crop_cer": "CER of the crop's greedy output",
        "flagged": "the greedy output trips the trigram loop rule at TAU",
        "medoid_out_chars": "normalised characters of the medoid's output; the GT-free stand-in for gt_chars",
        "cer_medoid_out_chars": "normalised characters of the CER medoid's output",
        "greedy_out_chars": "normalised characters of the crop's greedy output",
        "gt_chars": "normalised GT characters",
    },
}
TABLES = list(COLUMNS) + ["dropped"]
FINISHED = {"downloaded", "failed", "expired", "cancelled"}


def stage_finished(name: str) -> bool:
    """Every chunk of the stage is downloaded or terminally failed. A stage still
    downloading is left out whole rather than letting its missing samples drop
    crops from the stages that are complete."""
    bj = OCR_ROOT / name / "batches.json"
    return bj.exists() and all(c["status"] in FINISHED for c in json.loads(bj.read_text()))


def read_stage(name: str) -> pd.DataFrame | None:
    raw = OCR_ROOT / name / "raw"
    if not stage_finished(name) or not list(raw.glob("*_output.jsonl")):
        return None
    res = pd.DataFrame.from_dict(load_results(raw), orient="index").rename_axis("custom_id").reset_index()
    res = res[res.error.isna() & res.ocr_text.notna()]
    res["crop_id"] = res.custom_id.str.replace(r"__s\d+$", "", regex=True)
    res["sample"] = res.custom_id.str.extract(r"__s(\d+)$")[0].fillna("0").astype(int)
    return res[["crop_id", "sample", "ocr_text", "finish_reason"]]


def fingerprint(preset: str, dpi: int, temps: list[float]) -> dict:
    """Everything a model x DPI part depends on."""
    stages = {}
    for t in temps:
        raw = OCR_ROOT / f"sc_{preset}_{dpi}_t{t:g}" / "raw"
        done = stage_finished(f"sc_{preset}_{dpi}_t{t:g}")
        stages[f"{t:g}"] = sorted((f.name, f.stat().st_size) for f in raw.glob("*.jsonl")) if done and raw.exists() else []
    return {
        "stages": stages, "tau": TAU, "taus": TAUS, "ztaus": ZTAUS, "max_resamples": MAX_RESAMPLES, "ks": KS, "n_draws": N_DRAWS,
        "pool_ks": POOL_KS, "pool_draws": POOL_DRAWS, "normalisation": NORMALISATION,
        "manifest_sha256": hashlib.sha256(CROPS_MANIFEST.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def cached_part(job: tuple[str, int, list[float]], force: bool) -> tuple[str, bool]:
    """Build one model x DPI part unless its cache is current. Returns (dir, rebuilt)."""
    preset, dpi, temps = job
    part = OUT_DIR / "parts" / f"{preset}_{dpi}"
    fp = fingerprint(preset, dpi, temps)
    stamp = part / "fingerprint.json"
    if not force and stamp.exists() and json.loads(stamp.read_text()) == fp:
        return str(part), False
    res = build_one(job)
    part.mkdir(parents=True, exist_ok=True)
    stamp.unlink(missing_ok=True)  # an interrupted write never looks current
    for name in TABLES:
        res.get(name, pd.DataFrame()).to_parquet(part / f"{name}.parquet", index=False)
    stamp.write_text(json.dumps(fp, indent=1))
    return str(part), True


class Output:
    """One normalised output: its Counter (for SpACER) and edit distance to its GT (for CER)."""

    def __init__(self, text: str, ref_text: str):
        self.text = normalise(text)
        self.counter = text_to_counter(self.text)
        self.edits = Levenshtein.distance(ref_text, self.text)


def compressibility(text: str) -> float:
    """1 - zlib-compressed size / size; 0 for empty text, which cannot loop."""
    b = text.encode()
    return 1 - len(zlib.compress(b)) / len(b) if b else 0.0


def pairwise_cer(crop: list[Output]) -> np.ndarray:
    """CER between a crop's samples: [a, b] has sample a as reference and b as prediction."""
    texts = [o.text for o in crop]
    return cdist(texts, texts, scorer=Levenshtein.distance) / np.maximum(1, [len(x) for x in texts])[:, None]


def build_one(job: tuple[str, int, list[float]]) -> dict[str, pd.DataFrame]:
    preset, dpi, temps = job
    model = PRESET_NAMES[preset]
    base = {"model": model, "dpi": dpi}
    gt = pd.read_csv(CROPS_MANIFEST)
    gt = gt[gt.dpi == dpi].rename(columns={"custom_id": "crop_id"})[["crop_id", "page_id", "gt_text"]]

    stages = {t: read_stage(f"sc_{preset}_{dpi}_t{t:g}") for t in temps}
    stages = {t: s for t, s in stages.items() if s is not None}
    if 0.0 not in stages:
        return {}
    n_samples = {t: int(s["sample"].max()) + 1 for t, s in stages.items()}

    # Keep crops with every sample of every stage, so all tables share one crop set.
    complete = set(gt.crop_id)
    for t, s in stages.items():
        per_crop = s.groupby("crop_id")["sample"].nunique()
        complete &= set(per_crop[per_crop == n_samples[t]].index)
    dropped = len(gt) - len(complete)
    gt = gt[gt.crop_id.isin(complete)].sort_values("crop_id").reset_index(drop=True)
    crop_ids = gt.crop_id.to_numpy()
    ref_text = [normalise(x) for x in gt.gt_text]
    ref = [text_to_counter(x) for x in ref_text]
    ref_len = np.array([len(x) for x in ref_text])
    page_rows = {p: g.index.to_numpy() for p, g in gt.groupby("page_id")}

    # raw[t][i][s] is the batch record, out[t][i][s] the scored Output, for sample s of crop i at T=t.
    raw, out = {}, {}
    for t, s in stages.items():
        by = {(r.crop_id, r.sample): r for r in s.itertuples(index=False)}
        raw[t] = [[by[(c, j)] for j in range(n_samples[t])] for c in crop_ids]
        out[t] = [[Output(r.ocr_text, ref_text[i]) for r in crop] for i, crop in enumerate(raw[t])]
    # crep[t][i, s] and capped[t][i, s]: the loop rule's inputs, for every output.
    crep = {t: np.array([[gt_free_feats(r.ocr_text)[2] for r in crop] for crop in raw[t]]) for t in stages}
    capped = {t: np.array([[r.finish_reason == "length" for r in crop] for crop in raw[t]]) for t in stages}
    # zrep[t][i, s]: compressibility beyond that of clean GT text of the same length.
    curve = np.polyfit(np.log1p(ref_len), [compressibility(x) for x in ref_text], 2)
    zrep = {t: np.array([[compressibility(o.text) - np.polyval(curve, np.log1p(len(o.text))) if o.text else 0.0
                          for o in crop] for crop in out[t]]) for t in stages}
    scores = {"trigram": (crep, TAUS), "zlib": (zrep, ZTAUS)}

    def crop_spacer(i: int, o: Output) -> float:
        return spacer(ref[i], o.counter)

    def crop_cer(i: int, o: Output) -> float:
        return o.edits / max(1, ref_len[i])

    def page_table(chosen: list[Output], **cols) -> pd.DataFrame:
        """One row per page, given the Output chosen for each crop."""
        return pd.DataFrame([
            {**base, **cols, "page_id": p,
             "page_spacer": spacer(sum((ref[i] for i in rows), Counter()),
                                   sum((chosen[i].counter for i in rows), Counter())),
             "page_cer": sum(chosen[i].edits for i in rows) / max(1, ref_len[rows].sum()),
             "gt_chars": int(ref_len[rows].sum())}
            for p, rows in page_rows.items()
        ])

    outputs, pages_single = [], []
    for t in stages:
        outputs.append(pd.DataFrame([
            {**base, "temp": t, "crop_id": c, "page_id": gt.page_id[i], "sample": j,
             "crop_spacer": crop_spacer(i, o), "crop_cer": crop_cer(i, o),
             "crep": crep[t][i, j], "zrep": zrep[t][i, j], "capped": capped[t][i, j],
             "out_chars": len(o.text), "gt_chars": int(ref_len[i])}
            for i, c in enumerate(crop_ids) for j, o in enumerate(out[t][i])
        ]))
        for j in range(n_samples[t]):
            pages_single.append(page_table([crop[j] for crop in out[t]], temp=t, sample=j))
    outputs = pd.concat(outputs, ignore_index=True)

    greedy = outputs[outputs.temp == 0.0].set_index("crop_id").loc[crop_ids]
    flag = ((greedy.crep > TAU) | greedy.capped).to_numpy()
    g_out = [crop[0] for crop in out[0.0]]

    strategies, disagreement = [], []
    rng = np.random.default_rng(dpi)
    repair_rng = np.random.default_rng(dpi + 1)  # separate, so the all_medoid draws do not depend on TAUS
    pool_rng = np.random.default_rng(dpi + 2)  # separate again, so the tables above do not depend on POOL_KS
    flagged_rows = np.flatnonzero(flag)
    for t in stages:
        if t == 0.0:
            continue
        n = n_samples[t]
        m = min(MAX_RESAMPLES, n)
        for d in range(N_DRAWS):
            order = np.argsort(repair_rng.random((len(gt), n)), axis=1)[:, :m]  # the order samples are drawn in
            o_capped = np.take_along_axis(capped[t], order, 1)
            for rule, (score, taus) in scores.items():
                o_score = np.take_along_axis(score[t], order, 1)
                for tau in taus:
                    flagged = (score[0.0][:, 0] > tau) | capped[0.0][:, 0]
                    ok = (o_score <= tau) & ~o_capped
                    found = ok.any(1)
                    # first sample that passes, else the least repetitive (a capped sample ranks below any uncapped)
                    pick = np.where(found, ok.argmax(1), (o_score + 10 * o_capped).argmin(1))
                    drawn = np.where(flagged, np.where(found, pick + 1, m), 0)
                    repaired = [out[t][i][order[i, pick[i]]] if flagged[i] else g_out[i] for i in range(len(gt))]
                    strategies.append(page_table(
                        repaired, temp=t, k=m, draw=d, strategy="repair", rule=rule, tau=tau,
                        calls_per_crop=1 + drawn.mean(), exhausted=(flagged & ~found).mean()))
        # P[i, a, b] = SpACER with sample a as reference and sample b as prediction;
        # S adds both directions, for the medoid and the disagreement; C is the same with CER.
        P = np.array([[[spacer(crop[a].counter, crop[b].counter) if a != b else 0.0 for b in range(n)]
                       for a in range(n)] for crop in out[t]])
        S = P + P.transpose(0, 2, 1)
        Q = np.array([pairwise_cer(crop) for crop in out[t]])
        C = Q + Q.transpose(0, 2, 1)
        bad = (crep[t] > TAU) | capped[t]
        repetition = crep[t] + 10 * capped[t]  # a capped sample ranks below any uncapped
        rows, crops = flagged_rows[:, None], np.arange(len(flagged_rows))
        for k in [k for k in POOL_KS if k <= n]:
            for d in range(1 if k == n else POOL_DRAWS):
                idx = np.argsort(pool_rng.random((len(rows), n)), axis=1)[:, :k]
                clean = ~bad[rows, idx]
                found = clean.any(1)
                sub = S[rows[:, :, None], idx[:, :, None], idx[:, None, :]]
                clean_sums = np.where(clean[:, None, :], sub, 0.0).sum(2)
                clean_sums[~clean] = np.inf
                fallback = idx[crops, repetition[rows, idx].argmin(1)]
                first = clean.argmax(1)
                medoid = idx[crops, sub.sum(2).argmin(1)]
                drawn = np.where(found, first + 1, k).sum()
                for name, pick, n_drawn in [
                    ("repair_pool", np.where(found, idx[crops, first], fallback), drawn),
                    ("clean_medoid", np.where(found, idx[crops, clean_sums.argmin(1)], fallback), k * len(rows)),
                    ("flagged_medoid", medoid, k * len(rows)),
                ]:
                    chosen = list(g_out)
                    for i, p in zip(flagged_rows, pick):
                        chosen[i] = out[t][i][p]
                    strategies.append(page_table(
                        chosen, temp=t, k=k, draw=d, strategy=name, rule="trigram", tau=TAU,
                        calls_per_crop=1 + n_drawn / len(gt), exhausted=bad[flagged_rows, pick].sum() / len(gt)))
        for k in [k for k in KS if k <= n]:
            for d in range(1 if k == n else N_DRAWS):
                idx = np.argsort(rng.random((len(gt), n)), axis=1)[:, :k]
                sub = np.take_along_axis(np.take_along_axis(S, idx[:, :, None], 1), idx[:, None, :], 2)
                sub_cer = np.take_along_axis(np.take_along_axis(C, idx[:, :, None], 1), idx[:, None, :], 2)
                med = [out[t][i][m] for i, m in enumerate(idx[np.arange(len(gt)), sub.sum(2).argmin(1)])]
                med_cer = [out[t][i][m] for i, m in enumerate(idx[np.arange(len(gt)), sub_cer.sum(2).argmin(1)])]
                strategies.append(page_table(med, temp=t, k=k, draw=d, strategy="all_medoid", rule=None, tau=np.nan,
                                             calls_per_crop=float(k), exhausted=np.nan))
                strategies.append(page_table(med_cer, temp=t, k=k, draw=d, strategy="all_medoid_cer", rule=None, tau=np.nan,
                                             calls_per_crop=float(k), exhausted=np.nan))
                if k >= 2:
                    disagreement.append(pd.DataFrame({
                        **base, "temp": t, "k": k, "draw": d, "crop_id": crop_ids, "page_id": gt.page_id.to_numpy(),
                        # each unordered pair appears twice in sub, once per direction
                        "disagreement": sub.sum((1, 2)) / (2 * k * (k - 1)),
                        "disagreement_cer": sub_cer.sum((1, 2)) / (2 * k * (k - 1)),
                        "medoid_crop_spacer": [crop_spacer(i, o) for i, o in enumerate(med)],
                        "medoid_crop_cer": [crop_cer(i, o) for i, o in enumerate(med)],
                        "cer_medoid_crop_spacer": [crop_spacer(i, o) for i, o in enumerate(med_cer)],
                        "cer_medoid_crop_cer": [crop_cer(i, o) for i, o in enumerate(med_cer)],
                        "greedy_crop_spacer": greedy.crop_spacer.to_numpy(),
                        "greedy_crop_cer": greedy.crop_cer.to_numpy(),
                        "flagged": flag,
                        "medoid_out_chars": [len(o.text) for o in med],
                        "cer_medoid_out_chars": [len(o.text) for o in med_cer],
                        "greedy_out_chars": greedy.out_chars.to_numpy(),
                        "gt_chars": ref_len,
                    }))

    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    tables = {"outputs": outputs, "pages_single": cat(pages_single), "strategies": cat(strategies),
              "disagreement": cat(disagreement)}
    for name, df in tables.items():
        assert list(df.columns) == list(COLUMNS[name]), (name, list(df.columns))
    return {**tables, "dropped": pd.DataFrame([{**base, "dropped_crops": dropped, "crops": len(gt)}])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="rebuild every part, ignoring the cache")
    args = parser.parse_args()

    found: dict[tuple[str, int], list[float]] = {}
    for d in OCR_ROOT.glob("sc_*"):
        m = STAGE.match(d.name)
        if m and m["preset"] in PRESET_NAMES:
            found.setdefault((m["preset"], int(m["dpi"])), []).append(float(m["temp"]))
    jobs = [(p, dpi, sorted(ts)) for (p, dpi), ts in sorted(found.items())]

    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(tqdm(pool.map(cached_part, jobs, [args.force] * len(jobs)), total=len(jobs), desc="model x DPI"))
    print(f"{sum(r for _, r in parts)} part(s) rebuilt, {sum(not r for _, r in parts)} from cache\n")

    tables = {}
    for name in TABLES:
        dfs = [pd.read_parquet(Path(d) / f"{name}.parquet") for d, _ in parts]
        tables[name] = pd.concat([d for d in dfs if len(d)], ignore_index=True)
    dropped = tables.pop("dropped")
    for name, df in tables.items():
        df.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        temps = ", ".join(f"{t:g}" for t in sorted(df.temp.unique()))
        print(f"{name + '.parquet':22s} {len(df):>10,} rows   temps {temps}   columns: {', '.join(df.columns)}")

    coverage = tables["outputs"].groupby(["model", "dpi", "temp"]).crop_id.nunique()
    (OUT_DIR / "build_info.json").write_text(json.dumps({
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "normalisation": NORMALISATION, "tau": TAU, "taus": TAUS, "ztaus": ZTAUS, "max_resamples": MAX_RESAMPLES, "ks": KS,
        "n_draws": N_DRAWS, "pool_ks": POOL_KS, "pool_draws": POOL_DRAWS, "columns": COLUMNS,
        "stages": {f"{m}|{d}|{t:g}": int(n) for (m, d, t), n in coverage.items()},
        "dropped_incomplete_crops": dropped.to_dict("records"),
    }, indent=1))
    if dropped.dropped_crops.any():
        print("\nCrops dropped for missing samples:\n" + dropped[dropped.dropped_crops > 0].to_string(index=False))
    print(f"\nTables and column definitions (build_info.json) in {OUT_DIR}")


if __name__ == "__main__":
    main()
