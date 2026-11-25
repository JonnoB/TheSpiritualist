"""Build the 240 DPI production dataset: greedy text with clean-medoid repair.

Every region has one greedy output and five samples at T=1. A greedy output that
is a loop (`loops.is_loop`) is replaced by the medoid of its samples that are not
loops: the sample with the lowest summed SpACER to the others, both directions,
on normalised text. Blank samples cannot be chosen. A pool of two always ties, and
the lower sample index wins. When no sample is clean the region cannot be
repaired, and the least repetitive of the greedy output and the samples is kept,
uncapped first, with `repair_failed` set.

Disagreement is the mean pairwise SpACER of a region's returned samples, both
directions, loops included, which is the definition the grid calibration uses.
The page score is its mean over regions weighted by normalised final characters.

After repair, the model's own remarks are removed (`clean_text`). A reply that
opens by talking about the image ("There is no text on this page", "The text is
extremely faint and mostly illegible...") is not text from the page, so the
region keeps an empty text and the reply moves to `model_comment`. That includes
any partial transcription the reply goes on to offer, which is unreliable on the
near-blank crops that draw these replies. Figure placeholders that the olmOCR
prompt asks for (`![alt](page_x_y_w_h.png)`) are stripped from the text.

Writes to data/production_240_frames/:
    final_dataset.parquet  one row per kept region
    pages.parquet          one row per page
    samples.parquet        every T=1 sample
    term_hits.parquet      anachronism hits in the final text and in the samples
    run_summary.json       counts, tokens and failed requests

Usage:
    uv run scripts/pipeline/build_dataset_240.py [--workers 12]
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "pyarrow", "pillow", "tqdm", "mote_error"]
#
# [tool.uv.sources]
# mote_error = { path = "/home/jbantu/mote_error", editable = true }
# ///

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from mote_error.ocr import spacer, text_to_counter
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
from loops import LOOP_TAU, content_trigram_rate, is_loop  # noqa: E402
from normalise import NORMALISATION, normalise  # noqa: E402
from terms import find_terms  # noqa: E402

MANIFEST = PROJECT_ROOT / "data" / "production_240_frames" / "manifest.parquet"
GREEDY_RAW = PROJECT_ROOT / "output" / "ocr_frames_t0" / "raw"
SAMPLES_RAW = PROJECT_ROOT / "output" / "ocr_frames_t1_k5" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "production_240_frames"

KEEP_COLS = [
    "custom_id", "page_id", "filename", "issue_folder", "raw_path", "crop_path",
    "page_w", "page_h", "read_order", "label", "confidence", "mask_fill", "column_fill",
    "bx", "by", "bw", "bh", "crop_w", "crop_h",
]
PAD_PX = 6  # build_manifest's padding at 240 DPI: the band outside the mask's box
INK = 128  # grey level below which a pixel counts as ink
MAX_GAP_S = 300  # a longer gap between responses means the GPU was not working on this pass
# A model remark opens like this...
MODEL_OPENING = re.compile(
    r"(?i)^(?:there (?:is|are|was|were|does not appear to be) (?:no|any|currently no)\b"
    r"|the (?:text|page|image|document|provided|content)\b|this (?:page|image|document)\b"
    r"|i'm sorry|i am sorry|sorry\b|apologies|i cannot provide|i can't provide|unfortunately\b)"
)
# ...and its first sentence talks about the image. Both are needed: Victorian prose
# says "I am sorry" and "transcribe", but not in a sentence that does both.
MODEL_VOICE = re.compile(
    r"(?i)\b(?:transcrib\w*|illegible|legible|plain text|provided (?:image|page)|mathematical content"
    r"|visible|blank|faint|cut off|upside down|readable|empty|no (?:text|content))\b"
)
FIGURE = re.compile(r"!\[[^\]]*\]\([^)]*\.png\)")


def read_file(path: Path) -> tuple[list[dict], int]:
    """Successful records of one batch output file, and how many records failed.

    A request sent with n > 1 returns one choice per sample. Each becomes its own
    row keyed `<id>__sNN`, with the request's token counts split evenly so totals
    stay right.
    """
    rows, failed = [], 0
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            body = (rec.get("response") or {}).get("body") or {}
            choices = body.get("choices") or []
            if rec.get("error") or not choices:
                failed += 1
                continue
            usage = body.get("usage") or {}
            n = len(choices)
            for i, choice in enumerate(choices):
                rows.append({
                    "custom_id": rec["custom_id"] if n == 1 else f"{rec['custom_id']}__s{choice.get('index', i):02d}",
                    "text": choice.get("message", {}).get("content"),
                    "capped": choice.get("finish_reason") == "length",
                    "prompt_tokens": usage.get("prompt_tokens", 0) / n,
                    "completion_tokens": usage.get("completion_tokens", 0) / n,
                    "created": body.get("created"),
                })
    return rows, failed


def read_run(raw_dir: Path, workers: int) -> tuple[pd.DataFrame, int]:
    files = sorted(raw_dir.glob("*_output.jsonl"))
    with ProcessPoolExecutor(workers) as ex:
        parts = list(tqdm(ex.map(read_file, files, chunksize=8), total=len(files), desc=raw_dir.parent.name))
    df = pd.DataFrame([r for rows, _ in parts for r in rows])
    failed = sum(f for _, f in parts)
    failed += sum(1 for p in raw_dir.glob("*_error.jsonl") for line in p.open() if line.strip())
    if df.custom_id.duplicated().any():
        raise SystemExit(f"{raw_dir}: a custom_id came back twice, so token totals would double count")
    return df, failed


def clean_text(text: str | None) -> tuple[str, str | None, int]:
    """Text without model remarks or figure placeholders, the removed remark, and figures stripped."""
    text = text or ""
    figures = len(FIGURE.findall(text))
    if figures:
        text = FIGURE.sub("", text).strip()
    opening = text.lstrip(" \"'([")
    first = re.split(r"(?<=[.:])\s", opening, maxsplit=1)[0][:300]
    if MODEL_OPENING.match(opening) and MODEL_VOICE.search(first):
        return "", text, figures
    return text, None, figures


def gpu_hours(created: pd.Series) -> float:
    """Hours a pass spent generating: the time between responses, without long pauses."""
    gaps = np.diff(np.sort(created.to_numpy()))
    return round(float(gaps[gaps <= MAX_GAP_S].sum()) / 3600, 3)


def pairwise(counters: list) -> np.ndarray:
    """P[a, b]: SpACER with sample a as reference and sample b as prediction."""
    n = len(counters)
    p = np.zeros((n, n))
    for a, b in permutations(range(n), 2):
        p[a, b] = spacer(counters[a], counters[b])
    return p


def process_chunk(chunk: list[tuple]) -> tuple[list[dict], list[dict]]:
    """Choose each region's text and score it. Items are (id, greedy text, capped, samples)."""
    rows, hits = [], []
    for custom_id, greedy, capped, samples in chunk:
        # samples: (index, text, capped) for every sample that returned text
        norm = [normalise(s[1]) for s in samples]
        p = pairwise([text_to_counter(t) for t in norm])
        n = len(samples)
        disagreement = float(p.sum() / (n * (n - 1))) if n > 1 else np.nan
        sample_loop = np.array([is_loop(s[1], s[2]) for s in samples])
        flagged = is_loop(greedy, capped)
        rate = content_trigram_rate(greedy)

        text, kept, repaired, failed = greedy, -1, False, False
        usable = np.array([not bad and bool(t) for bad, t in zip(sample_loop, norm)])
        if flagged:
            idx = np.flatnonzero(usable)
            if len(idx):
                sums = (p + p.T)[np.ix_(idx, idx)].sum(1)
                best = int(idx[sums.argmin()])
                text, kept, repaired = samples[best][1], samples[best][0], True
            else:
                failed = True
                # (capped, repetition), greedy first so that it wins a tie
                pool = [(bool(capped), rate, -1, greedy)] + [
                    (bool(s[2]), content_trigram_rate(s[1]), s[0], s[1]) for s, t in zip(samples, norm) if t
                ]
                _, _, kept, text = min(pool, key=lambda c: c[:2])

        text, comment, figures = clean_text(text)
        final_norm = normalise(text)
        rows.append({
            "custom_id": custom_id,
            "text": text,
            "model_comment": comment,
            "figures_stripped": figures,
            "greedy_text": greedy if flagged else None,
            "flagged": flagged,
            "flag_reason": ("cap" if capped else "trigram") if flagged else None,
            "repaired": repaired,
            "repair_failed": failed,
            "n_samples": n,
            "n_clean": int(usable.sum()),
            "kept_sample": kept,
            "trigram_rate": rate,
            "capped": bool(capped),
            "disagreement": disagreement,
            "norm_chars": len(final_norm),
            "norm_words": len(final_norm.split()),
        })
        hits += [{"custom_id": custom_id, "source": "final", "sample": kept, "term": t} for t in find_terms(final_norm)]
        for s, t in zip(samples, norm):
            hits += [{"custom_id": custom_id, "source": "sample", "sample": s[0], "term": w} for w in find_terms(t)]
    return rows, hits


def pad_ink(path: str) -> float:
    """Ink share of the top and bottom padding bands, whichever is higher.

    Text in these bands lies outside the mask's box, so it belongs to a neighbour.
    """
    a = np.asarray(Image.open(path).convert("L")) < INK
    return float(max(a[:PAD_PX].mean(), a[-PAD_PX:].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    manifest = pd.read_parquet(MANIFEST)
    n_degenerate = int((~manifest.keep).sum())
    manifest = manifest[manifest.keep].reset_index(drop=True)

    greedy, greedy_failed = read_run(GREEDY_RAW, args.workers)
    samples, samples_failed = read_run(SAMPLES_RAW, args.workers)
    samples["base"] = samples.custom_id.str.replace(r"__s\d+$", "", regex=True)
    samples["sample"] = samples.custom_id.str.extract(r"__s(\d+)$")[0].astype(int)

    missing = set(manifest.custom_id) - set(greedy.custom_id)
    if missing:
        raise SystemExit(f"{len(missing)} kept regions have no greedy output, e.g. {sorted(missing)[:3]}")

    returned = samples[samples.text.notna()]
    by_region = {
        b: list(zip(g["sample"], g.text, g.capped))
        for b, g in tqdm(returned.groupby("base"), desc="Grouping samples")
    }
    g = greedy.set_index("custom_id").loc[manifest.custom_id]
    items = [(c, t, k, by_region.get(c, [])) for c, t, k in zip(g.index, g.text, g.capped)]
    chunks = [items[i : i + 1000] for i in range(0, len(items), 1000)]

    rows, hits = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for r, h in tqdm(ex.map(process_chunk, chunks), total=len(chunks), desc="Scoring regions"):
            rows += r
            hits += h
        ink = list(tqdm(ex.map(pad_ink, [str(PROJECT_ROOT / p) for p in manifest.crop_path], chunksize=500),
                        total=len(manifest), desc="Reading crops"))

    final = manifest[KEEP_COLS].assign(pad_ink=ink).merge(pd.DataFrame(rows), on="custom_id", validate="one_to_one")

    w = final.norm_chars.where(final.disagreement.notna(), 0)
    weighted = (final.disagreement.fillna(0) * w).groupby(final.page_id).sum() / w.groupby(final.page_id).sum()
    final["page_disagreement"] = final.page_id.map(weighted)
    final = final.sort_values(["page_id", "read_order"], ignore_index=True)

    pages = final.groupby(["issue_folder", "page_id"], as_index=False).agg(
        regions=("custom_id", "size"),
        loops=("flagged", "sum"),
        repaired=("repaired", "sum"),
        repair_failed=("repair_failed", "sum"),
        norm_chars=("norm_chars", "sum"),
        norm_words=("norm_words", "sum"),
        page_disagreement=("page_disagreement", "first"),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final.to_parquet(OUT_DIR / "final_dataset.parquet", index=False)
    pages.to_parquet(OUT_DIR / "pages.parquet", index=False)
    pd.DataFrame(hits).to_parquet(OUT_DIR / "term_hits.parquet", index=False)
    samples.assign(
        trigram_rate=[content_trigram_rate(t) if t is not None else np.nan for t in samples.text],
        loop=[t is not None and is_loop(t, c) for t, c in zip(samples.text, samples.capped)],
    )[["base", "sample", "text", "capped", "trigram_rate", "loop"]].rename(columns={"base": "custom_id"}).to_parquet(
        OUT_DIR / "samples.parquet", index=False
    )

    tokens = {
        name: {"prompt": int(d.prompt_tokens.sum()), "completion": int(d.completion_tokens.sum())}
        for name, d in [("greedy", greedy), ("samples", samples)]
    }
    summary = {
        "normalisation": NORMALISATION,
        "loop_tau": LOOP_TAU,
        "regions": len(final),
        "degenerate_regions_not_sent": n_degenerate,
        "pages": int(final.page_id.nunique()),
        "issues": int(final.issue_folder.nunique()),
        "failed_requests": {"greedy": greedy_failed, "samples": samples_failed},
        "samples_without_text": int(samples.text.isna().sum()),
        "regions_short_of_5_samples": int((final.n_samples < 5).sum()),
        "loops": int(final.flagged.sum()),
        "loops_cap": int((final.flag_reason == "cap").sum()),
        "loops_trigram": int((final.flag_reason == "trigram").sum()),
        "repaired": int(final.repaired.sum()),
        "repair_failed": int(final.repair_failed.sum()),
        "model_comments_removed": int(final.model_comment.notna().sum()),
        "figure_placeholders_stripped": int(final.figures_stripped.sum()),
        "tokens": tokens,
        "gpu_hours": {"greedy": gpu_hours(greedy.created), "samples": gpu_hours(samples.created)},
    }
    (OUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
