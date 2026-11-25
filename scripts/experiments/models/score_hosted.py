"""Score the hosted-API full-page runs (Datalab, LlamaParse) against the GT.

Reads every output/{datalab,llamaparse}/<run>/raw/<page>.json and scores it per
page against data/ordered_text/gt, with scripts/pipeline/normalise.py on both
sides:

    spacer    order-blind character-count error (mote_error), the main metric
    cer       Levenshtein / GT chars, against the GT in the reconstructed
              reading order. Each service uses its own reading order, so this
              also charges ordering differences.

The NLS original OCR (data/ordered_text/nls) is scored the same way as a
reference row. Writes output/hosted_scores.csv and prints a summary.

Usage:
    uv run scripts/experiments/models/score_hosted.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from mote_error.ocr import spacer, text_to_counter
from rapidfuzz.distance import Levenshtein

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
from normalise import NORMALISATION, normalise  # noqa: E402

GT_TEXT = PROJECT_ROOT / "data" / "ordered_text" / "gt"
NLS_TEXT = PROJECT_ROOT / "data" / "ordered_text" / "nls"
PROVIDERS = ["datalab", "llamaparse"]
OUT = PROJECT_ROOT / "output" / "hosted_scores.csv"
OUT_CHECK = PROJECT_ROOT / "output" / "hosted_page_check.csv"
PAGE_CHECK = PROJECT_ROOT / "data" / "production_240_frames" / "page_check.parquet"


_BANNER = re.compile(r"^(={60}|=== column \d+)$")


def read_dump(path: Path) -> str:
    """Page text from a build_ordered_text.py dump, without its scaffolding.

    The dumps are written for reading: a `# ...` header block, then a banner
    (`====` / `=== column N` / `====`) before each column. Neither is page text,
    and scored as text they are ~19k '=' characters per corpus that no OCR
    system emits.
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    while lines and lines[0].startswith("# "):
        lines.pop(0)
    return "\n".join(l for l in lines if not _BANNER.match(l))


def blocks_text(data) -> str:
    if not data:
        return ""
    data = json.loads(data) if isinstance(data, str) else data
    blocks = data.get("text_blocks") or []
    return "\n\n".join(b if isinstance(b, str) else str(b) for b in blocks)


def output_text(provider: str, rec: dict) -> str:
    if rec["endpoint"] == "extract":
        return blocks_text(rec.get("extraction_schema_json") if provider == "datalab" else rec.get("extract_result"))
    return rec.get("markdown") or ""


def score(gt: str, hyp: str) -> dict:
    g, h = normalise(gt), normalise(hyp)
    return {
        "ref_chars": len(g),
        "hyp_chars": len(h),
        "spacer": spacer(text_to_counter(g), text_to_counter(h)),
        "cer": Levenshtein.distance(g, h) / max(len(g), 1),
    }


def page_check_table(runs: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Score each run exactly as build_calibration_240.py's page check scores production.

    Reference: the GT paragraph texts of the page joined (page_check.gt_text).
    SpACER on the whole page; CER after sorting the output's paragraphs (blank-line
    separated blocks) by where their words fall in the GT, as the page check does
    with production regions.

    Tables are kept. Production drops the regions its parser labels as tables
    (the GT never transcribed tables), but Datalab lays out ordinary content --
    contents lists, notices -- as markdown tables that the GT does transcribe,
    so dropping its tables removes real text (pooled SpACER 0.0063 -> 0.0103 for
    convert). Keeping them charges any genuine table as insertions, which is
    conservative against the hosted services.
    """
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
    from build_calibration_240 import in_gt_order

    check = pd.read_parquet(PAGE_CHECK)
    rows = []
    for r in check.itertuples():
        ref = text_to_counter(r.gt_text)
        rows.append({"system": "production (parser + olmOCR, production scans)", "page": r.gt_page,
                     "gt_chars": r.gt_chars, "spacer": r.spacer, "cer": r.cer})
        rows.append({"system": "original NLS (production scans)", "page": r.gt_page,
                     "gt_chars": r.gt_chars, "spacer": r.nls_spacer, "cer": np.nan})
        for name, texts in runs.items():
            if r.gt_page not in texts:
                continue
            blocks = [normalise(b) for b in re.split(r"\n\s*\n", texts[r.gt_page])]
            blocks = [b for b in blocks if b]
            rows.append({
                "system": name, "page": r.gt_page, "gt_chars": r.gt_chars,
                "spacer": spacer(ref, text_to_counter(" ".join(blocks))),
                "cer": Levenshtein.distance(r.gt_text, " ".join(in_gt_order(blocks, r.gt_text))) / len(r.gt_text),
            })
    return pd.DataFrame(rows)


def pooled(d: pd.DataFrame, col: str) -> float:
    """GT-character-weighted mean, the page check's `measured` figure."""
    d = d[d[col].notna()]
    return float((d[col] * d.gt_chars).sum() / d.gt_chars.sum()) if len(d) else np.nan


def main():
    gt = {p.stem: read_dump(p) for p in sorted(GT_TEXT.glob("*.txt"))}
    runs: dict[str, dict[str, str]] = {}
    rows = [{"system": "original (NLS)", "page": p, **score(t, read_dump(NLS_TEXT / f"{p}.txt"))} for p, t in gt.items()]
    for provider in PROVIDERS:
        for run_dir in sorted((PROJECT_ROOT / "output" / provider).glob("*/raw")):
            for f in sorted(run_dir.glob("*.json")):
                rec = json.loads(f.read_text())
                runs.setdefault(f"{provider} {run_dir.parent.name}", {})[rec["page"]] = output_text(provider, rec)
                rows.append(
                    {
                        "system": f"{provider} {run_dir.parent.name}",
                        "page": rec["page"],
                        # A failed job scores as an empty page: the text is lost.
                        "failed": str(rec.get("status", "")).upper() == "FAILED" or rec.get("success") is False,
                        **score(gt[rec["page"]], output_text(provider, rec)),
                    }
                )
    df = pd.DataFrame(rows)
    df["failed"] = df["failed"].fillna(False).astype(bool)
    df["normalisation"] = NORMALISATION
    df["length_ratio"] = df.hyp_chars / df.ref_chars
    df.to_csv(OUT, index=False)
    summary = df.groupby("system").agg(
        pages=("page", "size"),
        failed=("failed", "sum"),
        spacer_mean=("spacer", "mean"),
        spacer_median=("spacer", "median"),
        cer_mean=("cer", "mean"),
        cer_median=("cer", "median"),
        len_ratio_median=("length_ratio", "median"),
        len_ratio_min=("length_ratio", "min"),
    )
    print(summary.round(4).to_string())
    print(f"\nper-page scores -> {OUT}")

    check = page_check_table(runs)
    check.to_csv(OUT_CHECK, index=False)
    print("\nLike-for-like with the production page check (GT paragraph text,")
    print("CER after sorting paragraphs into GT order; pooled = GT-character-weighted mean):")
    summary = check.groupby("system").apply(
        lambda d: pd.Series({
            "pages": len(d),
            "spacer_pooled": pooled(d, "spacer"),
            "spacer_median": d.spacer.median(),
            "cer_pooled": pooled(d, "cer"),
            "cer_median": d.cer.median(),
        }),
        include_groups=False,
    ).sort_values("spacer_pooled")
    print(summary.round(4).to_string())
    print(f"\nper-page scores -> {OUT_CHECK}")


if __name__ == "__main__":
    main()
