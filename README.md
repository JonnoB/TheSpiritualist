# TheSpiritualist

A repo for creating a dataset from The Spiritualist 19th Centuary periodical.

Mask2Former segments each scanned page into regions; every region is cropped at
300 DPI and OCR'd by olmOCR through Doubleword's batch API. A router then picks
the ~10% of outputs most likely to have collapsed and re-runs just those at a
higher temperature, and the two passes are merged into the final dataset.

## Pipeline

The scripts in `scripts/pipeline/` are nodes, not steps: the middle four run
once for the cold (temperature 0) pass and again for the hot (temperature 1)
resend, with different arguments. Hence verb names rather than numbers.

```mermaid
flowchart TD
    predictions[/"Mask2Former RLE predictions"/] --> manifest
    scans[/"data/raw_files 380-400 DPI scans"/] --> manifest

    manifest["build_manifest.py<br/>manifest.parquet"] --> crops["build_crops.py<br/>236k PNG crops @ 300 DPI"]

    crops --> cbatch["build_batch.py<br/>--temperature 0"]
    cbatch --> csubmit["submit_batch.py"] --> cdown["download_results.py"]
    cdown --> cres["build_results.py<br/>results_cold.parquet"]

    cres --> route["route.py --threshold 0.7<br/>routing.parquet<br/>hot_manifest.parquet"]

    route --> hbatch["build_batch.py<br/>--temperature 1"]
    hbatch --> hsubmit["submit_batch.py"] --> hdown["download_results.py"]
    hdown --> hres["build_results.py<br/>results_hot.parquet"]

    cres --> final["build_final_dataset.py<br/>final_dataset.parquet"]
    hres --> final
    route --> final

    router[/"router_rf.joblib<br/>from the routing notebook"/] --> route

    classDef reused fill:#e8f0fe,stroke:#4a6fa5
    class cbatch,csubmit,cdown,cres,hbatch,hsubmit,hdown,hres reused
```

Shaded nodes are the four scripts that run twice — once for the cold pass, once
for the routed resample.

Routing exists because greedy decoding occasionally collapses: the model falls
into a loop and emits the same fragment until it is cut off. A random forest
scores every cold output on four features derived from the returned text alone —
length, word count, trigram repetition and gzip compression ratio — and the
regions most likely to have collapsed are resampled at temperature 1, where a
different sampling path usually escapes the loop.

## Running it

Once, to prepare the crops:

```bash
uv run scripts/pipeline/build_manifest.py
uv run scripts/pipeline/build_crops.py
```

The cold pass:

```bash
uv run scripts/pipeline/build_batch.py \
    --manifest data/production/manifest.parquet \
    --output-root output/ocr_prod_t0 --no-resize --temperature 0
uv run scripts/pipeline/submit_batch.py --output-root output/ocr_prod_t0 --concurrency 4
uv run scripts/pipeline/download_results.py --output-root output/ocr_prod_t0
uv run scripts/pipeline/build_results.py \
    --results-root output/ocr_prod_t0 --out data/production/results_cold.parquet
```

Routing needs `data/production/router_rf.joblib`, written by the *Export the
router* cell in `notebooks/selfconsistency_hybrid_routing.py`:

```bash
uv run scripts/pipeline/route.py --sweep          # inspect the operating points
uv run scripts/pipeline/route.py --threshold 0.7  # commit the selection
```

The hot pass is the same four nodes against the routed subset:

```bash
uv run scripts/pipeline/build_batch.py \
    --manifest data/production/hot_manifest.parquet \
    --output-root output/ocr_prod_t1 --no-resize --temperature 1
uv run scripts/pipeline/submit_batch.py --output-root output/ocr_prod_t1 --concurrency 4
uv run scripts/pipeline/download_results.py --output-root output/ocr_prod_t1
uv run scripts/pipeline/build_results.py \
    --manifest data/production/hot_manifest.parquet \
    --results-root output/ocr_prod_t1 --out data/production/results_hot.parquet
```

Then merge, with the hot text taking precedence where it exists:

```bash
uv run scripts/pipeline/build_final_dataset.py --text-dir output/pages
```

## Artifacts

| path | what |
|---|---|
| `data/production/manifest.parquet` | one row per segmented region: geometry at 300 DPI, label, reading order, crop path |
| `data/crops_300/<issue>/` | the crops themselves, grayscale PNG |
| `data/production/results_cold.parquet` | manifest + temperature-0 OCR text |
| `data/production/routing.parquet` | every region scored: features, P(catastrophe), rank, selected |
| `data/production/hot_manifest.parquet` | manifest rows for the resample, so `build_batch.py` runs unchanged |
| `data/production/results_hot.parquet` | manifest subset + temperature-1 OCR text |
| `data/production/final_dataset.parquet` | the deliverable: one row per region with the chosen text |

The cold and hot parquets are both kept: the final dataset carries only the
chosen text, so the pairwise comparison lives upstream.

## Notes

Crops are sent with `--no-resize`: some of regions exceed olmOCR's 1288-pixel
anchor, and letting the default cap apply would silently drop those to a median
of 228 effective DPI, below the band the DPI ablation calibrated.

**Known limitation in the routing.** The router is trained on ground-truth
crops in which mastheads supply 17 of the 33 positive labels and fail at 34.7%.
Production headers share the mastheads' shape — very short output — without
their difficulty, so the router assigns high confidence on brevity alone:
headers and headlines are 85% of the regions it scores at P=1.0, against 11%
running text. Resampling is applied uniformly at P ≥ 0.7 regardless, so the
corpus is over-resampled rather than under-resampled. Better routing needs a
larger ground-truth set with production's class balance, and is left to further
work.

`scripts/experiments/` holds the DPI and self-consistency ablations that chose
300 DPI and the routing model; `scripts/gt_prep/` builds the ground-truth crops
those depend on.

## Ground-truth benchmark crops

The benchmark is 50 hand-transcribed pages (49 usable; see below). There are
**two separate crop sets** cut from them, built from different inputs for
different experiments. They must not be mixed.

| | Column segments (legacy) | Paragraph crops (current) |
|---|---|---|
| Unit | one crop per page column or masthead (425 per DPI) | one crop per paragraph (1,694 per DPI) |
| Built from | `data/spiritualist_gt_ssu_bboxes.csv` | `data/gt_line_boxes.csv` |
| Built by | `scripts/gt_prep/build_native_crops.py`, then `scripts/experiments/dpi/build_dpi_variants.py` | `scripts/experiments/dpi/build_gt_paragraphs.py` |
| Output | `data/data_crops_gt_native/`, `data/data_crops_gt_dpi/` | `data/gt_paragraphs/` |
| Used by | the DPI ablation, the `selfconsistency_*` runs, the routing notebook, `notebooks/pixel_budget_check.py` | the multi-model sampling and DPI experiment |

Both apply the hand-corrected front-page masthead boxes in
`data/masthead_boxes_corrected.csv`.

**The two inputs use the same `ssu_id` strings to mean different regions.** In
`spiritualist_gt_ssu_bboxes.csv`, `ssu_1_col_1` is a whole page column; in
`gt_line_boxes.csv` it is an article segment within a column, and spanning
headings are separate `span` regions. Never join the two crop sets, or their
results, on `ssu_id`.

### How the paragraph crops are built

`data/gt_line_boxes.csv` (one row per GT text line, with its box at 300 DPI
and its text) is extracted from the labelled ALTO files in
`data/ocr_gt_with_ssu/` by `scripts/extract_ssu_line_boxes.py`. From it,
`build_gt_paragraphs.py` does the following:

1. Lines side by side on one baseline (e.g. "No. 7." beside "VoL. I.") are
   merged into visual rows; stacked lines never are.
2. Each region is split into paragraphs. A paragraph starts after a short row
   (ending well before the right margin) when the next row is indented, or after
   a vertical gap of more than a line-height.
3. Single-row paragraphs are merged into a neighbour: a region's first one
   merges down, any other merges up. A row still alone joins the paragraph
   directly above or below it in the same column, if that adds no other text.
4. Lines inside a corrected masthead box form one crop at exactly that box.
5. Each crop is its lines' envelope, padded but clipped at half the gap to any
   line outside it, so neighbouring columns and paragraphs stay out.
6. Each crop is cut from `data/spiritualist_images_original/` at 300 DPI and
   downsampled to 100, 120, 140, 160, 200, 240 and 300 DPI.

A crop's reference text is exactly the text of the GT lines it was built
from. No layout parser is involved, so error measured on these crops is OCR
error alone.

```bash
uv run scripts/experiments/dpi/build_gt_paragraphs.py          # first build
uv run scripts/experiments/dpi/build_gt_paragraphs.py --force  # rebuild (see below)
```

| file in `data/gt_paragraphs/` | what |
|---|---|
| `manifest.csv` | one row per crop per DPI: `custom_id`, `crop_path`, `gt_text`, size. Batches are built from this. |
| `paragraphs.csv` | one row per paragraph: box at 300 DPI and the row indices of `gt_line_boxes.csv` it holds |
| `crops/` | the PNGs, named `<page_id>_<ssu_id>_p<NN>_dpi<N>.png` |
| `build_info.json` | provenance: input file checksums, settings, git commit, counts |

The build **stops with an error** unless every GT line on a built page lands
in exactly one crop with its text unchanged, crop ids are unique and every
masthead correction was applied. Page `0017_p017` has line boxes but no page
image, so it is skipped with a warning.

`notebooks/gt_paragraph_check.py` imports the same segmentation code. It shows
crop sizes against the parser's regions, each page with its crops drawn, the
rows where the two paragraph rules disagree, the longest paragraphs, and the
crops that still contain part of another line.

### Rules that keep crops and ground truth matched

- **Do not rebuild after submitting batches.** Batches match OCR output to
  crops by `custom_id`, and an id does not record which build it came from: a
  rebuild with different settings can reuse an id for a different crop and
  text. The script refuses to overwrite an existing build without `--force`.
  Only pass it if no batch was submitted against the old build, or you will
  rerun those batches.
- **Keep the provenance with the batches.**
  `scripts/experiments/dpi/build_selfconsistency_manifest.py` copies
  `build_info.json` beside every manifest it makes from these crops, as
  `crops_build_info.json`. If a batch's copy does not match
  `data/gt_paragraphs/build_info.json`, its results belong to a different
  build.
- **If an input changes** (the line boxes, a masthead correction, the page
  images), rebuild with `--force` and rerun every batch made from the old
  crops. The input checksums in `build_info.json` show which inputs a build
  used.
- **Score against the manifest's `gt_text`,** never against text looked up
  from another file by `ssu_id`.
