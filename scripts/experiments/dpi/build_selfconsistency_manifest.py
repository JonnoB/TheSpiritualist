"""Build a replicated manifest for an N-sample self-consistency run.

Takes the DPI-variant manifest, keeps one DPI level (default 160), and emits
N copies of every crop with a per-sample custom_id suffix (`__sNN`) so each
sample is a distinct batch request pointing at the *same* crop image. The
shared crop_path means the batch builder encodes each image once and reuses a
byte-identical data URL across its N samples.

Downstream (scoring) recovers the base crop by stripping the `__sNN` suffix.

Usage:
    uv run scripts/experiments/dpi/build_selfconsistency_manifest.py [OPTIONS]

Options:
    --dpi-manifest PATH  DPI-variant manifest (default: data/data_crops_gt_dpi/manifest.csv)
    --dpi N              DPI level to sample (default: 160)
    --samples N          Number of samples per crop (default: 30)
    --output PATH        Output manifest (default: data/selfconsistency_160/manifest.csv)
    --base-ids PATH      Optional text file of DPI-free crop ids (e.g. 0002_p002_ssu_1_col_1),
                         one per line; restricts the manifest to those crops (pilot runs)
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas"]
# ///

import argparse
import shutil
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpi-manifest", default="data/data_crops_gt_dpi/manifest.csv")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--output", default="data/selfconsistency_160/manifest.csv")
    parser.add_argument("--base-ids")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent.parent
    df = pd.read_csv(project_root / args.dpi_manifest)
    base = df[df["dpi"] == args.dpi].reset_index(drop=True)
    if base.empty:
        raise SystemExit(f"No crops at dpi={args.dpi} in {args.dpi_manifest}")
    if args.base_ids:
        # Ids are DPI-free so one list selects the same crops at every DPI level.
        keep = set((project_root / args.base_ids).read_text().split())
        base = base[base.custom_id.str.replace(r"_dpi\d+$", "", regex=True).isin(keep)]
        base = base.reset_index(drop=True)
        print(f"--base-ids: kept {len(base)} of {len(keep)} listed crops")

    rows = []
    for r in base.itertuples(index=False):
        for i in range(args.samples):
            rows.append(
                {
                    "custom_id": f"{r.custom_id}__s{i:02d}",
                    "base_custom_id": r.custom_id,
                    "sample": i,
                    "crop_path": r.crop_path,
                    "page_id": r.page_id,
                    "ssu_id": r.ssu_id,
                    "dpi": r.dpi,
                    "gt_text": r.gt_text,
                }
            )

    out = pd.DataFrame(rows)
    out_path = project_root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    # Crop ids do not encode which build of the crops they name, so carry the
    # build's provenance alongside every manifest made from it.
    build_info = (project_root / args.dpi_manifest).parent / "build_info.json"
    if build_info.exists():
        shutil.copy(build_info, out_path.parent / "crops_build_info.json")
        print(f"Copied crop provenance -> {out_path.parent / 'crops_build_info.json'}")
    print(
        f"Built {len(out)} rows ({len(base)} crops x {args.samples} samples "
        f"at {args.dpi} DPI) -> {out_path}"
    )


if __name__ == "__main__":
    main()
