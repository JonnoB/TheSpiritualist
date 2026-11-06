"""Upload the images a batch will send to the R2 bucket, so requests can carry a
link instead of inline base64.

Each crop is encoded exactly as build_batch.py would send it: once unresized
(the sampling grid builds with --no-resize) and once per model `max_long_side`
(the presets' default cap, which changes only crops larger than it). Each
encoding is stored under the SHA-256 of its bytes: `img/<sha256>.png`. Content
addressing means an image is uploaded once however many models, temperatures
and samples use it, and a key can never point at different pixels -- a rebuilt
crop gets a new key.

Production sends crops unresized, so --no-resize uploads only that encoding
rather than one per preset as well.

Writes `<manifest dir>/image_keys.csv` (crop_path, max_long_side, key, bytes;
max_long_side is 0 for the unresized encoding), which build_batch.py
--image-keys reads to sign links. Keys already in the
bucket are skipped, so re-running after an interruption only uploads the rest.

Needs R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in .env.

Usage:
    uv run scripts/pipeline/upload_images.py [--manifest data/gt_paragraphs/manifest.csv]
    uv run scripts/pipeline/upload_images.py \
        --manifest data/production_240/manifest.parquet --no-resize
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["boto3", "pandas", "pillow", "pyarrow", "python-dotenv", "tqdm"]
# ///

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from dotenv import load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from build_batch import MODEL_PRESETS, encode_crop  # noqa: E402


def r2_client():
    """S3 client for the project's R2 bucket, from the credentials in .env."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        region_name="auto",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4", max_pool_connections=32),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", default="data/gt_paragraphs/manifest.csv")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--no-resize", action="store_true",
                        help="Upload only the unresized encoding (what --no-resize batches send)")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent
    load_dotenv(project_root / ".env")
    s3, bucket = r2_client(), os.environ["R2_BUCKET"]

    manifest_path = project_root / args.manifest
    if manifest_path.suffix == ".parquet":
        # Production manifests flag rather than drop unusable boxes, and
        # build_crops.py only cuts the kept ones.
        manifest = pd.read_parquet(manifest_path, columns=["crop_path", "keep"])
        crops = manifest[manifest.keep].crop_path.drop_duplicates()
    else:
        crops = pd.read_csv(manifest_path, usecols=["crop_path"]).crop_path.drop_duplicates()
    limits = [0]  # 0 = no resize
    if not args.no_resize:
        limits += sorted({p["max_long_side"] for p in MODEL_PRESETS.values()})

    existing = set()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="img/"):
        existing.update(o["Key"] for o in page.get("Contents", []))

    def process(crop_path: str) -> list[dict]:
        rows, seen = [], {}
        for limit in limits:
            png = encode_crop(project_root / crop_path, limit or None)
            key = f"img/{hashlib.sha256(png).hexdigest()}.png"
            if key not in existing and key not in seen.values():
                s3.put_object(Bucket=bucket, Key=key, Body=png, ContentType="image/png")
            seen[limit] = key
            rows.append({"crop_path": crop_path, "max_long_side": limit, "key": key, "bytes": len(png)})
        return rows

    with ThreadPoolExecutor(args.workers) as pool:
        rows = [r for batch in tqdm(pool.map(process, crops), total=len(crops), desc="Uploading")
                for r in batch]

    keys = pd.DataFrame(rows)
    out = manifest_path.parent / "image_keys.csv"
    keys.to_csv(out, index=False)
    unique = keys.drop_duplicates("key")
    print(f"{len(crops)} crops x {len(limits)} size limits -> {len(unique)} distinct images, "
          f"{unique.bytes.sum() / 1e6:.0f} MB ({len(existing)} were already in the bucket)")
    print(f"Keys: {out}")


if __name__ == "__main__":
    main()
