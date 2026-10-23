"""Downsample raw NLS newspaper scans to 120 DPI.

Walks data/raw_files/<issue_id>/<file>.2.jpg, reads each image's EXIF DPI
(falling back to --default-dpi if missing), resizes to the target DPI using
LANCZOS, and writes all images to a single flat output directory.

Filenames are globally unique NLS file IDs, so flattening is safe.

Usage:
    uv run scripts/downsample_raw_files.py [OPTIONS]

Options:
    --input PATH         Input directory (default: data/raw_files)
    --output PATH        Output directory (default: data/raw_files_120dpi)
    --target-dpi N       Target DPI (default: 120)
    --default-dpi N      Fallback native DPI when EXIF is missing (default: 380)
    --quality N          JPEG save quality 1-95 (default: 85)
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["Pillow", "tqdm"]
# ///

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/raw_files")
    parser.add_argument("--output", default="data/raw_files_120dpi")
    parser.add_argument("--target-dpi", type=int, default=120)
    parser.add_argument("--default-dpi", type=int, default=380)
    parser.add_argument("--quality", type=int, default=85)
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    input_dir = project_root / args.input
    output_dir = project_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg") and p.is_file()
    )

    if not images:
        print(f"No JPG files found under {input_dir}")
        return

    print(f"Found {len(images)} images. Downsampling to {args.target_dpi} DPI -> {output_dir}")

    skipped = 0
    for img_path in tqdm(images, desc="Downsampling"):
        try:
            img = Image.open(img_path)
            w, h = img.size

            exif_dpi = img.info.get("dpi")
            native_dpi = exif_dpi[0] if exif_dpi else args.default_dpi

            scale = args.target_dpi / native_dpi
            if scale < 1.0:
                new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
                resized = img.resize((new_w, new_h), Image.LANCZOS)
            else:
                resized = img

            if resized.mode not in ("RGB", "L"):
                resized = resized.convert("RGB")

            out_path = output_dir / img_path.name
            resized.save(
                out_path,
                format="JPEG",
                quality=args.quality,
                dpi=(args.target_dpi, args.target_dpi),
            )
        except Exception as e:
            print(f"  WARNING: skipped {img_path.name}: {e}")
            skipped += 1

    print(f"Done: {len(images) - skipped} images written, {skipped} skipped -> {output_dir}")


if __name__ == "__main__":
    main()
