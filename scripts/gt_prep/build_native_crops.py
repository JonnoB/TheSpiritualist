"""Build native-resolution SSU crops from the GT bounding boxes.

The GT bboxes in data/spiritualist_gt_ssu_bboxes.csv are defined against
data/spiritualist_images_original/<page_id>.jpg, which is exactly 2479x3508 --
pixel-identical to the coordinate frame the boxes are recorded in. No scaling
is needed; crop directly.

(An earlier version of this script scaled boxes onto data/raw_files instead,
assuming it was just a higher-resolution rescan of the same pages. That
assumption was wrong -- raw_files is a different scan, and a per-page scale
factor cannot recover the true alignment, only image registration could. That
's out of scope for now, so raw_files is not used here.)

If data/masthead_boxes_corrected.csv exists (built via
notebooks/masthead_editor.py), any (page_id, ssu_id) row it contains
overrides the box from spiritualist_gt_ssu_bboxes.csv -- this is how the
manually-corrected masthead boxes (decorative titles whose ascenders exceed
the original recorded box) get applied.

Usage:
    uv run scripts/gt_prep/build_native_crops.py [OPTIONS]

Options:
    --bboxes PATH      Path to GT bboxes CSV (default: data/spiritualist_gt_ssu_bboxes.csv)
    --overrides PATH   Path to manual box corrections (default: data/masthead_boxes_corrected.csv)
    --images PATH      Path to source images (default: data/spiritualist_images_original)
    --output PATH      Output directory for crops + manifest (default: data/data_crops_gt_native)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bboxes", default="data/spiritualist_gt_ssu_bboxes.csv")
    parser.add_argument("--overrides", default="data/masthead_boxes_corrected.csv")
    parser.add_argument("--images", default="data/spiritualist_images_original")
    parser.add_argument("--output", default="data/data_crops_gt_native")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    bboxes_path = project_root / args.bboxes
    overrides_path = project_root / args.overrides
    images_dir = project_root / args.images
    output_dir = project_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(bboxes_path)

    if overrides_path.exists():
        overrides = pd.read_csv(overrides_path).set_index(["page_id", "ssu_id"])
        n_override_rows = len(overrides)
    else:
        overrides = None
        n_override_rows = 0

    manifest_rows = []
    n_ok, n_missing, n_overridden = 0, 0, 0
    page_cache = {}

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Cropping SSU boxes"):
        page_id = row.page_id
        image_path = images_dir / f"{page_id}.jpg"
        if not image_path.exists():
            tqdm.write(f"Warning: source image not found, skipping: {image_path}")
            n_missing += 1
            continue

        if page_id not in page_cache:
            page_cache[page_id] = Image.open(image_path)
        img = page_cache[page_id]

        x, y, width, height = row.x, row.y, row.width, row.height
        if overrides is not None and (page_id, row.ssu_id) in overrides.index:
            o = overrides.loc[(page_id, row.ssu_id)]
            x, y, width, height = o.x, o.y, o.width, o.height
            n_overridden += 1

        crop = img.crop((x, y, x + width, y + height))
        crop_filename = f"{page_id}_{row.ssu_id}.png"
        crop_path = output_dir / crop_filename
        crop.save(crop_path, format="PNG")

        manifest_rows.append(
            {
                "crop_path": str(crop_path.relative_to(project_root)),
                "page_id": page_id,
                "ssu_id": row.ssu_id,
                "gt_text": row.gt_text,
                "native_w": crop.width,
                "native_h": crop.height,
            }
        )
        n_ok += 1

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = output_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"Built {n_ok} native crops ({n_missing} missing pages, {n_overridden}/{n_override_rows} overrides applied) -> {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
