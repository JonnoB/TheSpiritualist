"""Generate downsampled DPI variants of the native GT crops for the DPI ablation.

Native crops (data/data_crops_gt_native) are 300 DPI (data/spiritualist_images_original's
EXIF DPI -- the source the GT boxes are actually defined against). For each
crop, resizes by dpi/300 for each DPI in the ladder and writes a manifest
with a `custom_id` column (page_id_ssuid_dpiN) so downstream batch processing
and scoring never need to parse filenames.

300 is the ceiling: it's the native resolution of the source image, so
anything above that would be upsampling with no extra information.

Usage:
    uv run scripts/experiments/dpi/build_dpi_variants.py [OPTIONS]

Options:
    --native-manifest PATH  Path to native crop manifest (default: data/data_crops_gt_native/manifest.csv)
    --output PATH            Output directory (default: data/data_crops_gt_dpi)
    --native-dpi N           DPI of the native crops (default: 300)
    --dpi-levels N [N ...]   DPI levels to generate (default: 300 280 260 240 220 200 180 160 140 120 100 72)
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "Pillow", "tqdm"]
# ///

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

DEFAULT_DPI_LEVELS = [300, 280, 260, 240, 220, 200, 180, 160, 140, 120, 100, 72]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-manifest", default="data/data_crops_gt_native/manifest.csv")
    parser.add_argument("--output", default="data/data_crops_gt_dpi")
    parser.add_argument("--native-dpi", type=int, default=300)
    parser.add_argument("--dpi-levels", type=int, nargs="+", default=DEFAULT_DPI_LEVELS)
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent.parent
    native_manifest_path = project_root / args.native_manifest
    output_dir = project_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    native_df = pd.read_csv(native_manifest_path)

    manifest_rows = []
    for row in tqdm(native_df.itertuples(index=False), total=len(native_df), desc="Building DPI variants"):
        native_path = project_root / row.crop_path
        img = Image.open(native_path)
        w, h = img.size

        for dpi in args.dpi_levels:
            scale = dpi / args.native_dpi
            if scale < 1.0:
                resized = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
            else:
                resized = img  # native (or requested >= native): no upsampling

            custom_id = f"{row.page_id}_{row.ssu_id}_dpi{dpi}"
            crop_filename = f"{custom_id}.png"
            crop_path = output_dir / crop_filename
            resized.save(crop_path, format="PNG")

            manifest_rows.append(
                {
                    "crop_path": str(crop_path.relative_to(project_root)),
                    "custom_id": custom_id,
                    "page_id": row.page_id,
                    "ssu_id": row.ssu_id,
                    "dpi": dpi,
                    "gt_text": row.gt_text,
                    "resized_w": resized.width,
                    "resized_h": resized.height,
                }
            )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = output_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"Built {len(manifest)} DPI-variant crops ({len(native_df)} crops x {len(args.dpi_levels)} DPI levels) -> {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
