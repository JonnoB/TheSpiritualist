"""Cut the 300-DPI crops named by the manifest out of the source scans.

Works page by page: each scan is decoded once, resized once to the 300-DPI
frame the manifest's crop boxes are expressed in, and every region on that page
is cut from the same array. Decoding a 400-DPI scan costs ~70 MB and dominates
the runtime, so doing it once per page rather than once per box is the whole
reason this stage is page-major.

Crops land in data/crops_300/<issue_folder>/ rather than one flat directory --
at ~230k files a single directory makes every later glob painful. They are kept
on disk (not streamed straight into a batch) because the temperature-1 resend
pass needs to re-encode the flagged subset without re-decoding the scans.

Re-running skips crops that already exist, so an interrupted run resumes.

Usage:
    uv run scripts/pipeline/build_crops.py [OPTIONS]

Options:
    --manifest PATH    Manifest parquet (default: data/production/manifest.parquet)
    --output PATH      Crop root; must match the manifest's crop_path (default: data/crops_300)
    --colour MODE      'rgb' keeps the scan's channels, 'grey' converts to L (default: grey)

Grayscale is the default on size: the scans carry a sepia cast, but as RGB the
kept crops come to ~110 GB on disk plus ~150 GB of base64 batch input, against
~150 GB free. As L they are ~38 GB and ~52 GB. Newsprint ink/paper contrast
survives desaturation, so the cast is tone rather than information.
    --workers N        Parallel page workers (default: cpu_count - 1)
    --limit-pages N    Only process the first N pages (dry run)
    --all              Include boxes with keep=False (degenerate slivers)
    --force            Rewrite crops that already exist
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow", "Pillow", "tqdm"]
# ///

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None


def build_page(task: tuple) -> tuple:
    """Cut every crop for one page. Returns (n_written, n_skipped, error or None)."""
    project_root, raw_path, page_w, page_h, colour, force, boxes = task
    try:
        pending = [b for b in boxes if force or not (project_root / b["crop_path"]).exists()]
        if not pending:
            return 0, len(boxes), None

        img = Image.open(project_root / raw_path)
        img = img.convert("L" if colour == "grey" else "RGB")
        if img.size != (page_w, page_h):
            img = img.resize((page_w, page_h), Image.LANCZOS)

        for b in pending:
            out_path = project_root / b["crop_path"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            crop = img.crop(
                (b["crop_x"], b["crop_y"], b["crop_x"] + b["crop_w"], b["crop_y"] + b["crop_h"])
            )
            crop.save(out_path, format="PNG")
        return len(pending), len(boxes) - len(pending), None
    except Exception as exc:  # noqa: BLE001 -- one bad scan must not kill the run
        return 0, 0, f"{raw_path}: {exc!r}"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", default="data/production/manifest.parquet")
    parser.add_argument("--output", default="data/crops_300")
    parser.add_argument("--colour", choices=["rgb", "grey"], default="grey")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit-pages", type=int)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    df = pd.read_parquet(project_root / args.manifest)

    if not args.all:
        df = df[df.keep]

    # The manifest bakes the crop root into crop_path; a mismatched --output
    # would silently write somewhere the batch builder will not look.
    root_in_manifest = Path(df.crop_path.iloc[0]).parents[1].as_posix()
    if root_in_manifest != args.output.rstrip("/"):
        parser.error(
            f"--output {args.output!r} does not match the manifest's crop root "
            f"{root_in_manifest!r}; rebuild the manifest with --crops-dir to change it"
        )

    cols = ["crop_path", "crop_x", "crop_y", "crop_w", "crop_h"]
    tasks = []
    for (raw_path, page_w, page_h), group in df.groupby(
        ["raw_path", "page_w", "page_h"], sort=True
    ):
        tasks.append(
            (project_root, raw_path, page_w, page_h, args.colour, args.force,
             group[cols].to_dict("records"))
        )
    if args.limit_pages:
        tasks = tasks[: args.limit_pages]

    print(f"{len(tasks)} page(s), {sum(len(t[6]) for t in tasks)} crop(s), {args.workers} worker(s), {args.colour}.")

    n_written = n_skipped = 0
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(build_page, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Cropping pages"):
            written, skipped, error = fut.result()
            n_written += written
            n_skipped += skipped
            if error:
                errors.append(error)
                tqdm.write(f"  ERROR {error}")

    print(f"Done: {n_written} crop(s) written, {n_skipped} already present, {len(errors)} page(s) failed.")


if __name__ == "__main__":
    main()
