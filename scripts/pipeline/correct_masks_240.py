"""Undo the batch-padding squeeze on the raw predictions, then fill the columns.

Each mask covers the page's share of its padded batch canvas, so the true page is
the top-left 1/x_stretch by 1/y_stretch of the mask's frame. That window is resized
back to the full frame (see build_registration_240.py). fakenewslib's column fill then
runs on the corrected masks, because it finds columns in the mask's own pixel frame
and so should not run on squeezed ones.

Two checks are reported rather than assumed. No mask pixel should lie in the padded
area, since the model never saw anything there. And a page that was not squeezed
goes through unchanged, so it must match the existing filled predictions exactly.

Writes data/production_240_mask/predictions.jsonl and correction_report.json.

Usage:
    uv run scripts/pipeline/correct_masks_240.py [--workers 12]
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "pyarrow", "pillow", "pycocotools", "tqdm", "mote_error"]
#
# [tool.uv.sources]
# mote_error = { path = "/home/jbantu/mote_error", editable = true }
# ///

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from mote_error.types import MaskInstance
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PREDICTIONS = PROJECT_ROOT / "data" / "spiritualist_predictions"
RAW = PREDICTIONS / "fakenewslib_results_all_spiritualist.jsonl"
FILLED = PREDICTIONS / "fakenewslib_results_all_spiritualist_filled.jsonl"
REGISTRATION = PROJECT_ROOT / "data" / "production_240" / "page_registration.parquet"
OUT_DIR = PROJECT_ROOT / "data" / "production_240_mask"
COLUMN_FILL = Path("/home/jbantu/fakenewslib/src/fakenewslib/inference/column_fill.py")

# Loaded from its file: importing the fakenewslib package pulls in its PDF stack.
_spec = importlib.util.spec_from_file_location("column_fill", COLUMN_FILL)
column_fill = importlib.util.module_from_spec(_spec)
sys.modules["column_fill"] = column_fill
_spec.loader.exec_module(column_fill)


def decode(rle: dict) -> np.ndarray:
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode()}).astype(bool)


def encode(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": list(mask.shape), "counts": rle["counts"].decode("ascii")}


def unsqueeze(mask: np.ndarray, x_stretch: float, y_stretch: float) -> tuple[np.ndarray, int]:
    """Resize the page's window of the mask to the full frame; also the pixels outside it."""
    h, w = mask.shape
    keep_h, keep_w = min(h, math.ceil(h / y_stretch)), min(w, math.ceil(w / x_stretch))
    outside = int(mask.sum() - mask[:keep_h, :keep_w].sum())
    window = Image.fromarray(mask[:keep_h, :keep_w].astype(np.uint8) * 255)
    return np.array(window.resize((w, h), Image.NEAREST)) > 0, outside


def correct_page(item: tuple) -> dict:
    records, x_stretch, y_stretch = item
    masks, outside = [], 0
    for r in records:
        mask = decode(r["rle"])
        if x_stretch > 1 or y_stretch > 1:
            mask, lost = unsqueeze(mask, x_stretch, y_stretch)
            outside += lost
        masks.append(mask)

    instances = [MaskInstance(mask=m, label=r["class"], score=r.get("confidence")) for m, r in zip(masks, records)]
    filled, fills = column_fill.fill_columns(instances)
    kinds = {f.index: ("new" if f.kind == "new" else "extended") for f in fills}

    page = {k: records[0][k] for k in ("filename", "image_path", "image_width", "image_height")}
    out = []
    for i, inst in enumerate(filled):
        base = records[i] if i < len(records) else {**page, "ocr_text": None, "class": inst.label, "confidence": None}
        out.append({**base, "rle": encode(inst.mask), "column_fill": kinds.get(i)})
    return {
        "records": out,
        "outside": outside,
        "pixels": int(sum(m.sum() for m in masks)),
        "fills": dict(Counter(f.kind for f in fills)),
    }


def read_pages(path: Path) -> dict:
    pages = defaultdict(list)
    with path.open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                pages[r["filename"]].append(r)
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    registration = pd.read_parquet(REGISTRATION).set_index("filename")
    pages = read_pages(RAW)
    items = [(recs, registration.x_stretch[f], registration.y_stretch[f]) for f, recs in pages.items()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    with ProcessPoolExecutor(args.workers) as ex, (OUT_DIR / "predictions.jsonl").open("w") as fh:
        for filename, res in tqdm(zip(pages, ex.map(correct_page, items, chunksize=8)), total=len(items), desc="Pages"):
            results[filename] = res
            for record in res["records"]:
                fh.write(json.dumps(record) + "\n")

    # A page that was not squeezed must come out identical to the existing fill.
    old = read_pages(FILLED)
    same = changed = 0
    for filename, res in results.items():
        if registration.affected[filename]:
            continue
        a = [(r["class"], r["rle"]["counts"]) for r in res["records"]]
        b = [(r["class"], r["rle"]["counts"]) for r in old[filename]]
        same, changed = (same + 1, changed) if a == b else (same, changed + 1)

    affected = [f for f in results if registration.affected[f]]
    outside = pd.Series({f: results[f]["outside"] / max(1, results[f]["pixels"]) for f in affected})
    fills = Counter()
    for res in results.values():
        fills.update(res["fills"])
    report = {
        "pages": len(results),
        "affected_pages": len(affected),
        "unaffected_pages_matching_existing_fill": same,
        "unaffected_pages_differing": changed,
        "affected_pages_with_mask_pixels_in_padding": int((outside > 0).sum()),
        "worst_share_of_mask_pixels_in_padding": float(outside.max()),
        "pages_with_over_1pct_in_padding": outside[outside > 0.01].round(4).to_dict(),
        "regions": sum(len(r["records"]) for r in results.values()),
        "fills": dict(fills),
    }
    (OUT_DIR / "correction_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
