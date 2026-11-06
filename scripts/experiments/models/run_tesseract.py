"""Run Tesseract over the GT paragraph crops: the deterministic baseline.

Tesseract is the OCR engine most digital-humanities corpora were built with, so
it is the baseline the VLMs have to beat. It is also the control for the
self-consistency experiment: an LSTM/CTC recogniser does not decode
autoregressively, so it cannot fall into a repetition loop and has no sampling
temperature. It therefore runs once per crop and contributes a greedy-only row
to every comparison.

Writes `results.csv` (custom_id, ocr_text, error) in the same layout as the
batch runs, so the analysis notebooks read it like any other run. Tesseract is
told each crop's DPI, since the crops carry it only in their filename.

Usage:
    uv run scripts/experiments/models/run_tesseract.py [OPTIONS]

Options:
    --manifest PATH        DPI-variant manifest (default: data/gt_paragraphs/manifest.csv)
    --dpi N [N ...]        DPI levels to run (default: 100 120 140 160 200 240 300)
    --output-root PATH     Output directory (default: output/ocr_batches/tesseract_para)
    --lang LANG            Tesseract language (default: eng)
    --psm N                Page segmentation mode (default: 3, Tesseract's own default)
    --workers N            Parallel processes (default: all cores)

The legacy run on the column-segment crops (data/data_crops_gt_dpi) is in
output/ocr_batches/legacy_column_crops/tesseract_dpi.
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "tqdm"]
# ///

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def ocr(crop: Path, dpi: int, lang: str, psm: int) -> tuple:
    """Return (text, error) for one crop."""
    # One thread per process: parallelism comes from the pool, and Tesseract's
    # own OpenMP threading oversubscribes the cores when run many-at-once.
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    proc = subprocess.run(
        ["tesseract", str(crop), "stdout", "-l", lang, "--psm", str(psm), "--dpi", str(dpi)],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        return None, proc.stderr.strip() or f"exit {proc.returncode}"
    return proc.stdout.strip(), None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", default="data/gt_paragraphs/manifest.csv")
    parser.add_argument("--dpi", type=int, nargs="+", default=[100, 120, 140, 160, 200, 240, 300])
    parser.add_argument("--output-root", default="output/ocr_batches/tesseract_para")
    parser.add_argument("--lang", default="eng")
    parser.add_argument("--psm", type=int, default=3)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent.parent
    df = pd.read_csv(project_root / args.manifest)
    df = df[df.dpi.isin(args.dpi)].reset_index(drop=True)

    def run(row):
        return ocr(project_root / row.crop_path, row.dpi, args.lang, args.psm)

    with ThreadPoolExecutor(args.workers) as pool:
        out = list(tqdm(pool.map(run, df.itertuples(index=False)), total=len(df), desc="Tesseract"))

    res = pd.DataFrame(
        {
            "custom_id": df.custom_id,
            "ocr_text": [t for t, _ in out],
            "error": [e for _, e in out],
        }
    )
    out_dir = project_root / args.output_root
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "results.csv", index=False)
    print(
        f"Wrote {len(res)} rows ({res.error.notna().sum()} errors) at DPI "
        f"{sorted(df.dpi.unique().tolist())} -> {out_dir / 'results.csv'}"
    )


if __name__ == "__main__":
    main()
