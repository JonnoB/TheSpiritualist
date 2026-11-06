"""Build Doubleword batch-input JSONL files (chunked) from data/data_crops.

Reads the crop manifest, encodes each crop as a base64 PNG, and writes
chunked JSONL batch files ready for upload to Doubleword.

Usage:
    uv run scripts/pipeline/build_batch.py [OPTIONS]

Options:
    --manifest PATH       Path to manifest CSV (default: data/data_crops/manifest.csv)
    --crops-dir PATH      Path to crop images (default: data/data_crops)
    --output-root PATH    Output directory (default: output/ocr_batches)
    --limit N             Only process first N rows (dry run)
    --force               Rebuild even if batches already submitted
    --model MODEL         Model preset: olmocr, lightonocr, deepseek-ocr (default: olmocr)
    --max-long-side N     Override the model preset's resize cap
    --max-tokens N        Override the model preset's max_tokens (for token-capped regions)
    --n N                 Completions per request (sampling experiments: one request
                          returns N samples, so each image is uploaded once, not N times)
    --top-p P             Override the preset's top_p (lightonocr bakes in 0.9; cross-model
                          sampling experiments set 1.0 so every model samples the same way)
    --no-resize           Disable the resize cap entirely; send crops at their encoded size
                          (use this when the manifest's images are already deliberately sized,
                          e.g. a DPI ablation, so the preset's cap doesn't silently clobber them)
    --chunk-requests N    Requests per chunk file (default and maximum 45,000)
    --image-keys PATH     Send each image as a signed R2 link instead of inline base64. PATH is
                          the image_keys.csv written by upload_images.py; every crop must be in
                          it at this run's resize cap. Links expire after 7 days, so submit
                          within that window. Request files shrink from ~MB to ~KB per image.

If the manifest has a `custom_id` column it is used verbatim; otherwise each
crop's filename stem is used, as before.

Examples:
    uv run scripts/pipeline/build_batch.py
    uv run scripts/pipeline/build_batch.py --limit 10 --force
    uv run scripts/pipeline/build_batch.py --model lightonocr
    uv run scripts/pipeline/build_batch.py --no-resize --manifest data/data_crops_gt_dpi/manifest.csv --crops-dir data/data_crops_gt_dpi
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["boto3", "pandas", "pyarrow", "Pillow", "python-dotenv", "tqdm"]
# ///

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image
from tqdm import tqdm

MAX_CHUNK_BYTES = 180_000_000  # stay under Doubleword's 200MB-per-file cap
MAX_CHUNK_REQUESTS = 45_000  # stay under Doubleword's 50,000-requests-per-file cap
LINK_EXPIRY_S = 7 * 24 * 3600  # the longest an S3-style presigned link may live

MODEL_PRESETS = {
    "olmocr": {
        "model_id": "allenai/olmOCR-2-7B-1025-FP8",
        "prompt": (
            "Attached is one page of a document that you must process. Just return the "
            "plain text representation of this document as if you were reading it "
            "naturally. Convert equations to LateX and tables to HTML.\n"
            "If there are any figures or charts, label them with the following markdown "
            "syntax ![Alt text describing the contents of the figure]"
            "(page_startx_starty_width_height.png)"
        ),
        "max_long_side": 1288,
        "extra_body": {"max_tokens": 4096},
    },
    "lightonocr": {
        "model_id": "lightonai/LightOnOCR-2-1B-bbox-soup",
        "prompt": None,
        "max_long_side": 1540,
        "extra_body": {"max_tokens": 4096, "temperature": 0.2, "top_p": 0.9},
    },
    "deepseek-ocr": {
        "model_id": "deepseek-ai/DeepSeek-OCR-2",
        "prompt": "Free OCR.",
        "max_long_side": 1288,
        "extra_body": {"max_tokens": 4096},
    },
}


def data_url(image_bytes: bytes) -> str:
    """Inline PNG bytes as a base64 data URL."""
    return "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")


def build_request(custom_id: str, image_url: str, preset: dict) -> dict:
    """Build a single Doubleword batch request dict for an image.

    Args:
        custom_id: Unique identifier for the image/crop.
        image_url: A base64 data URL (see data_url) or an https link to the PNG.
        preset: Model configuration from MODEL_PRESETS.

    Returns:
        A dict representing one line in the batch JSONL file.
    """
    content = []
    if preset["prompt"] is not None:
        content.append({"type": "text", "text": preset["prompt"]})
    content.append({"type": "image_url", "image_url": {"url": image_url}})
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": preset["model_id"],
            "messages": [{"role": "user", "content": content}],
            **preset["extra_body"],
        },
    }


def encode_crop(crop_path: Path, max_long_side: Optional[int]) -> bytes:
    """Open an image, resize if the longest side exceeds *max_long_side*, and return PNG bytes.

    Args:
        crop_path: Path to the image file.
        max_long_side: Maximum allowed pixels for the longest side, or None to
            skip resizing entirely (e.g. when the source image is already
            deliberately sized, as in a DPI ablation).

    Returns:
        PNG-encoded image bytes.
    """
    img = Image.open(crop_path)
    w, h = img.size
    if max_long_side is not None and max(w, h) > max_long_side:
        scale = max_long_side / max(w, h)
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class ChunkWriter:
    """Write batch requests into chunked JSONL files.

    Splits output across multiple files to respect platform limits on
    file size and request count per batch file.
    """
    def __init__(self, input_dir: Path, project_root: Path, max_requests: int = MAX_CHUNK_REQUESTS):
        self.input_dir = input_dir
        self.max_requests = max_requests
        self.project_root = project_root
        self.index = 0
        self.size = 0
        self.count = 0
        self.fh = None
        self.chunks = []  # list of {chunk_file, n_requests}
        self._open_new()

    def _open_new(self):
        """Close the current chunk (if any) and open a new JSONL file."""
        if self.fh is not None:
            self.fh.close()
            self.chunks.append(
                {
                    "chunk_file": str(self.path.relative_to(self.project_root)),
                    "n_requests": self.count,
                    "status": "built",
                }
            )
        self.path = self.input_dir / f"batch_{self.index:04d}.jsonl"
        self.fh = open(self.path, "w")
        self.index += 1
        self.size = 0
        self.count = 0

    def add(self, line: dict):
        """Add a request dict to the current chunk, rolling over if limits are hit."""
        encoded = (json.dumps(line) + "\n").encode("utf-8")
        if self.count > 0 and (
            self.size + len(encoded) > MAX_CHUNK_BYTES or self.count >= self.max_requests
        ):
            self._open_new()
        self.fh.write(encoded.decode("utf-8"))
        self.size += len(encoded)
        self.count += 1

    def close(self):
        """Close the current chunk and record its metadata in the chunk list."""
        if self.fh is not None:
            self.fh.close()
            self.chunks.append(
                {
                    "chunk_file": str(self.path.relative_to(self.project_root)),
                    "n_requests": self.count,
                    "status": "built",
                }
            )
            self.fh = None


def main():
    """Parse CLI args and build chunked batch input files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/data_crops/manifest.csv")
    parser.add_argument("--crops-dir", default="data/data_crops")
    parser.add_argument("--output-root", default="output/ocr_batches")
    parser.add_argument("--limit", type=int, help="Only process the first N manifest rows (for a dry run)")
    parser.add_argument("--force", action="store_true", help="Rebuild even if batches.json has submitted/downloaded entries")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS), default="olmocr")
    parser.add_argument("--max-long-side", type=int, help="Override the model preset's resize cap")
    parser.add_argument(
        "--no-resize",
        action="store_true",
        help="Disable the resize cap entirely; encode crops at their existing size",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature to inject into every request body (e.g. for self-consistency sampling)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Override the preset's max_tokens. Needed for regions that hit the cap: "
        "olmOCR renders tables as HTML, which is verbose enough that dense tables "
        "exhaust the default 4096 mid-table.",
    )
    parser.add_argument(
        "--n",
        type=int,
        help="Completions per request. Sampling experiments ask for all N samples of a "
        "crop in one request rather than N requests, so the image is uploaded once.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help="Override the preset's top_p. The lightonocr preset bakes in 0.9, so "
        "cross-model sampling experiments pass 1.0 to sample every model the same way.",
    )
    parser.add_argument(
        "--chunk-requests",
        type=int,
        default=MAX_CHUNK_REQUESTS,
        help="Requests per chunk file. Link mode wants small chunks: Doubleword fetches "
        "every linked image while accepting a file (~0.33 s each, one at a time), but "
        "accepts separate files in parallel.",
    )
    parser.add_argument(
        "--image-keys",
        help="image_keys.csv from upload_images.py: send signed R2 links instead of base64",
    )
    args = parser.parse_args()

    preset = MODEL_PRESETS[args.model]
    if args.temperature is not None:
        preset = {**preset, "extra_body": {**preset["extra_body"], "temperature": args.temperature}}
    if args.max_tokens is not None:
        preset = {**preset, "extra_body": {**preset["extra_body"], "max_tokens": args.max_tokens}}
    if args.top_p is not None:
        preset = {**preset, "extra_body": {**preset["extra_body"], "top_p": args.top_p}}
    if args.n is not None:
        preset = {**preset, "extra_body": {**preset["extra_body"], "n": args.n}}
    if args.no_resize:
        effective_max_long_side = None
    else:
        effective_max_long_side = args.max_long_side or preset["max_long_side"]
    project_root = Path(__file__).parent.parent.parent
    manifest_path = project_root / args.manifest
    crops_dir = project_root / args.crops_dir
    output_root = project_root / args.output_root
    input_dir = output_root / "input"
    batches_json_path = output_root / "batches.json"

    if batches_json_path.exists() and not args.force:
        existing = json.loads(batches_json_path.read_text())
        if any(b["status"] != "built" for b in existing):
            print(
                f"Error: {batches_json_path} already has submitted/downloaded batches. "
                "Re-run with --force to rebuild anyway (this won't cancel those batches).",
                file=sys.stderr,
            )
            sys.exit(1)

    input_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.suffix == ".parquet":
        df = pd.read_parquet(manifest_path)
    else:
        df = pd.read_csv(manifest_path)
    # The production manifest flags regions too thin to carry text; honour it
    # rather than spending a request on each one.
    if "keep" in df.columns:
        n_before = len(df)
        df = df[df.keep]
        print(f"Manifest has a `keep` column: using {len(df)} of {n_before} rows.")
    if args.limit:
        df = df.head(args.limit)

    has_custom_id_col = "custom_id" in df.columns

    if args.image_keys:
        # Link mode: the images are already in R2 under their content hash, so a
        # request carries a signed link. One link per image, reused by every
        # request for it, lets Doubleword fetch and process each image once.
        from dotenv import load_dotenv
        from upload_images import r2_client

        load_dotenv(project_root / ".env")
        s3, bucket = r2_client(), os.environ["R2_BUCKET"]
        keys = pd.read_csv(project_root / args.image_keys)
        keys = keys[keys.max_long_side == (effective_max_long_side or 0)].set_index("crop_path").key
        absent = sorted(set(df.crop_path) - set(keys.index))
        if absent:
            print(
                f"Error: {len(absent)} crop(s) have no uploaded image at this resize cap "
                f"({effective_max_long_side or 'none'}), e.g. {absent[:3]}. Run upload_images.py.",
                file=sys.stderr,
            )
            sys.exit(1)
        links = {}

    writer = ChunkWriter(input_dir, project_root, args.chunk_requests)
    # Cache the encoded bytes per crop. Beyond avoiding redundant re-encoding
    # when a manifest references the same image many times (e.g. N-sample
    # self-consistency runs), this guarantees every request for a given crop
    # carries a byte-identical data URL -- which lets Doubleword's infra
    # recognise them as one asset and upload/process it once.
    #
    # Only worth it when the manifest actually repeats crops: on the production
    # manifest every crop appears once, and caching would hold every encoded
    # image in memory (tens of GB) for no benefit.
    reuses_crops = df.crop_path.duplicated().any()
    encode_cache: dict = {}
    n_ok, n_missing = 0, 0
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Encoding crops"):
        # crop_path is relative to the project root and may name subdirectories
        # (the production crops are foldered by issue). Only fall back to
        # --crops-dir for legacy manifests whose crop_path is a bare filename.
        rel = Path(row.crop_path)
        crop_file = project_root / rel if len(rel.parts) > 1 else crops_dir / rel
        if not crop_file.exists():
            tqdm.write(f"Warning: crop not found, skipping: {crop_file}")
            n_missing += 1
            continue
        custom_id = row.custom_id if has_custom_id_col else crop_file.stem
        if args.image_keys:
            if row.crop_path not in links:
                links[row.crop_path] = s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": bucket, "Key": keys[row.crop_path]},
                    ExpiresIn=LINK_EXPIRY_S,
                )
            writer.add(build_request(custom_id, links[row.crop_path], preset))
            n_ok += 1
            continue
        if reuses_crops:
            if crop_file not in encode_cache:
                encode_cache[crop_file] = encode_crop(crop_file, effective_max_long_side)
            image_bytes = encode_cache[crop_file]
        else:
            image_bytes = encode_crop(crop_file, effective_max_long_side)
        writer.add(build_request(custom_id, data_url(image_bytes), preset))
        n_ok += 1
    writer.close()

    batches_json_path.write_text(json.dumps(writer.chunks, indent=2))

    resize_desc = "no resize cap" if effective_max_long_side is None else f"max_long_side={effective_max_long_side}"
    print(f"Built {len(writer.chunks)} chunk(s) covering {n_ok} crops ({n_missing} missing) using model '{args.model}' ({preset['model_id']}, {resize_desc}).")
    for c in writer.chunks:
        print(f"  {c['chunk_file']}: {c['n_requests']} requests")
    print(f"Tracking file: {batches_json_path}")


if __name__ == "__main__":
    main()
