"""Check a self-hosted greedy GT run against the Doubleword run of the same crops.

The model name is the same, but a different server could still read images
differently, so this is the go/no-go check before a full run. Mean prompt tokens
should match closely: a gap means images are being resized or handled differently.
CER should match to within noise, and many crops should come back word for word.

Usage:
    uv run scripts/pipeline/compare_gt_runs.py --new output/runpod_gt_t0
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "rapidfuzz", "tqdm"]
# ///

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "pipeline"))
from build_results import load_results  # noqa: E402
from normalise import normalise  # noqa: E402


def base_id(custom_id: str) -> str:
    return re.sub(r"__s\d+$", "", custom_id)


def prompt_tokens(raw_dir: Path) -> dict:
    tokens = {}
    for path in raw_dir.glob("*_output.jsonl"):
        for line in path.open():
            record = json.loads(line)
            usage = ((record.get("response") or {}).get("body") or {}).get("usage") or {}
            tokens[base_id(record["custom_id"])] = usage.get("prompt_tokens")
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", required=True, help="Batch root of the self-hosted run")
    parser.add_argument("--old", default="output/ocr_batches/sc_olmocr_240_t0")
    parser.add_argument("--manifest", default="data/gt_paragraphs/manifest.csv")
    args = parser.parse_args()

    gt = pd.read_csv(PROJECT_ROOT / args.manifest)
    gt = gt[gt.dpi == 240].set_index("custom_id").gt_text
    old_raw, new_raw = PROJECT_ROOT / args.old / "raw", PROJECT_ROOT / args.new / "raw"
    old = {base_id(c): r["ocr_text"] for c, r in load_results(old_raw).items() if r["ocr_text"] is not None}
    new = {base_id(c): r["ocr_text"] for c, r in load_results(new_raw).items() if r["ocr_text"] is not None}
    ids = [c for c in gt.index if c in old and c in new]
    print(f"Crops in both runs: {len(ids)} of {len(gt)}")

    truth = [normalise(gt[c]) for c in ids]
    old_text, new_text = [normalise(old[c]) for c in ids], [normalise(new[c]) for c in ids]
    chars = sum(map(len, truth))
    for name, texts in (("Doubleword", old_text), ("Self-hosted", new_text)):
        print(f"{name} CER: {sum(map(Levenshtein.distance, texts, truth)) / chars:.4f}")
    print(f"Identical text: {np.mean([a == b for a, b in zip(old_text, new_text)]):.1%} of crops")

    old_tokens, new_tokens = prompt_tokens(old_raw), prompt_tokens(new_raw)
    shared = [c for c in ids if old_tokens.get(c) and new_tokens.get(c)]
    print(f"Mean prompt tokens: Doubleword {np.mean([old_tokens[c] for c in shared]):.1f}, "
          f"self-hosted {np.mean([new_tokens[c] for c in shared]):.1f}")


if __name__ == "__main__":
    main()
