"""Build results.csv + pairwise_cache_cotescore.npz for the downloaded 300-DPI sweep.

Parses the locally-downloaded raw batch outputs (output/ocr_batches/legacy_column_crops/<root>/raw/
*_output.jsonl) into results.csv, then for the 30-sample hot runs computes the
per-crop x per-sample GT SpACER matrix G (and pairwise P) into pairwise_cache_cotescore.npz
-- byte-compatible with the 160-DPI artifacts the notebooks already consume.

Usage:
    uv run scripts/experiments/dpi/build_300_artifacts.py
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "numpy", "cotescore"]
#
# [tool.uv.sources]
# cotescore = { path = "/home/jbantu/cotescore", editable = true }
# ///

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from cotescore.ocr import spacer, text_to_counter

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT = PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops"
N_SAMPLES = 30


def normalize(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def parse_output_line(line: dict) -> dict:
    """(custom_id, ocr_text, error) from one batch-output JSONL record."""
    ocr_text = None
    response = line.get("response")
    if response is not None:
        choices = response.get("body", {}).get("choices", [])
        if choices:
            ocr_text = choices[0].get("message", {}).get("content")
    return {
        "custom_id": line.get("custom_id"),
        "ocr_text": ocr_text,
        "error": json.dumps(line["error"]) if line.get("error") else None,
    }


def build_results(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(root / "raw" / "*_output.jsonl"))):
        with open(f) as fh:
            for ln in fh:
                ln = ln.strip()
                if ln:
                    rows.append(parse_output_line(json.loads(ln)))
    df = pd.DataFrame(rows).drop_duplicates(subset="custom_id", keep="last")
    df.to_csv(root / "results.csv", index=False)
    print(f"  {root.name}: wrote {len(df)} results")
    return df


def build_cache(root: Path, manifest: pd.DataFrame):
    res = pd.read_csv(root / "results.csv")
    df = manifest.merge(res, on="custom_id", how="left")
    df["ocr_text"] = df["ocr_text"].fillna("")
    df["on"] = df["ocr_text"].map(normalize)
    df["gn"] = df["gt_text"].map(normalize)
    base = list(dict.fromkeys(df["base_custom_id"]))
    P = np.zeros((len(base), N_SAMPLES, N_SAMPLES))
    G = np.zeros((len(base), N_SAMPLES))
    for ci, b in enumerate(base):
        g = df[df["base_custom_id"] == b].sort_values("sample")
        cs = [text_to_counter(t) for t in g["on"].tolist()[:N_SAMPLES]]
        gc = text_to_counter(g["gn"].iloc[0])
        for a in range(len(cs)):
            G[ci, a] = spacer(gc, cs[a])
            for bb in range(a + 1, len(cs)):
                P[ci, a, bb] = spacer(cs[a], cs[bb])
                P[ci, bb, a] = spacer(cs[bb], cs[a])
    np.savez(root / "pairwise_cache_cotescore.npz", P=P, G=G, base_order=np.array(base, dtype=object))
    print(f"  {root.name}: cache G{G.shape} mean SpACER={G.mean():.4f}")


def main():
    hot_manifest = pd.read_csv(PROJECT_ROOT / "data" / "selfconsistency_300" / "manifest.csv")

    print("Parsing results.csv:")
    for name in ["selfconsistency_300_t0", "selfconsistency_300_t0.1",
                 "selfconsistency_300_t0.5", "selfconsistency_300"]:
        build_results(OUT / name)

    print("Building pairwise caches (30-sample hot runs):")
    for name in ["selfconsistency_300_t0.1", "selfconsistency_300_t0.5", "selfconsistency_300"]:
        build_cache(OUT / name, hot_manifest)

    print("Done.")


if __name__ == "__main__":
    main()
