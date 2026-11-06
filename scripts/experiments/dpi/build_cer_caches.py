"""Build per-crop x per-sample CER matrices for the 160 + 300 hot runs.

Mirrors the SpACER G matrix in pairwise_cache_cotescore.npz, but with jiwer CER, written
to a separate cer_cache.npz (G_cer, base_order) in each hot output dir so the
existing pairwise_cache_cotescore.npz is untouched. Greedy (t0) CER is cheap and computed
in the notebook directly.

Usage:
    uv run scripts/experiments/dpi/build_cer_caches.py
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "numpy", "jiwer"]
# ///

import re
from pathlib import Path

import numpy as np
import pandas as pd
from jiwer import cer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT = PROJECT_ROOT / "output" / "ocr_batches" / "legacy_column_crops"
N_SAMPLES = 30

# (manifest dir, [hot output dirs sharing that manifest])
GROUPS = [
    ("selfconsistency_160", ["selfconsistency_160_t0.1", "selfconsistency_160_t0.5", "selfconsistency_160"]),
    ("selfconsistency_300", ["selfconsistency_300_t0.1", "selfconsistency_300_t0.5", "selfconsistency_300"]),
]


def normalize(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def build(manifest_dir, hot_dir):
    manifest = pd.read_csv(PROJECT_ROOT / "data" / manifest_dir / "manifest.csv")
    res = pd.read_csv(OUT / hot_dir / "results.csv")
    df = manifest.merge(res, on="custom_id", how="left")
    df["ocr_text"] = df["ocr_text"].fillna("")
    df["on"] = df["ocr_text"].map(normalize)
    df["gn"] = df["gt_text"].map(normalize)
    base = list(dict.fromkeys(df["base_custom_id"]))
    G = np.zeros((len(base), N_SAMPLES))
    for ci, b in enumerate(base):
        g = df[df["base_custom_id"] == b].sort_values("sample")
        gt = g["gn"].iloc[0]
        preds = g["on"].tolist()[:N_SAMPLES]
        for a, p in enumerate(preds):
            # jiwer.cer errors on empty reference; empty pred vs nonempty gt = 1.0
            G[ci, a] = cer(gt, p) if gt else (0.0 if not p else 1.0)
    np.savez(OUT / hot_dir / "cer_cache.npz", G=G, base_order=np.array(base, dtype=object))
    print(f"  {hot_dir}: cer G{G.shape} mean={G.mean():.4f}")


def main():
    for manifest_dir, hot_dirs in GROUPS:
        print(f"{manifest_dir}:")
        for hot_dir in hot_dirs:
            build(manifest_dir, hot_dir)
    print("Done.")


if __name__ == "__main__":
    main()
