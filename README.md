# The Spiritualist




Tools for turning *The Spiritualist*, a 19th-century periodical, into a searchable text dataset. The source is the [National Library of Scotland](https://www.nls.uk/)'s digitised run: 416 issues and 6,365 scanned pages, from 1869 to 1880.

This project explores how repetition loops and hallucination can be reduced when performing OCR with opensource VLMs/



## How it works

```mermaid
flowchart LR
    scans[/"Page scans"/] --> segment["Find regions<br/>Mask2Former"]
    segment --> order["Recover page structure<br/>and reading order"]
    order --> crops["Cut one crop<br/>per region"]
    crops --> ocr["Read with olmOCR<br/>1 greedy + 5 sampled"]
    ocr --> repair["Repair failed reads"]
    repair --> dataset[/"Dataset"/]
```

1. **Find regions.** Mask2Former marks each text region on a page.
2. **Recover reading order.** Page structure is rebuilt from the positions of the regions,
   by splitting at column gutters. See [Reading order](docs/reading_order.md).
3. **Cut crops.** Each region is cut out at 240 DPI, following its mask.
4. **Read the text.** olmOCR reads each crop once greedily and five times at temperature 1.
5. **Repair failures.** Greedy decoding sometimes falls into a repeating loop. Those regions
   take the medoid of their samples that did not loop: the sample most like the others.


## Repository

| Path | What it holds |
| --- | --- |
| `scripts/pipeline/` | The main pipeline, from crops to dataset |
| `scripts/pipeline/frame_recovery.py` | Reading order as a standalone module (numpy and scipy only) |
| `scripts/experiments/` | DPI, sampling and reading-order experiments |
| `scripts/gt_prep/` | Ground-truth preparation |
| `notebooks/` | Analysis, as [marimo](https://marimo.io/) notebooks |
| `tests/` | Tests |

The scans, crops and outputs are not in this repository. Scripts run with
[uv](https://docs.astral.sh/uv/), which installs what each one needs:

```bash
uv run scripts/pipeline/build_mask_crops_240.py
```

## Licence

The code is under the [MIT License](LICENSE). The source scans belong to the National Library
of Scotland, which describes them as likely to be free of known copyright restrictions, with
item-level rights in its METS files.
