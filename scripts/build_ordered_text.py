#!/usr/bin/env python3
"""Write per-page plain-text dumps of the NLS OCR in reconstructed reading order.

The NLS ALTO (pdfalto over the digitised PDF) has no TextBlocks -- only a flat
list of TextLines whose document order is mostly, but not reliably, column-major.
Reading order is rebuilt geometrically:

    k       = round(text_span / median_line_width)     columns on the page
    centres = 1-D k-means over line left edges
    order   = sort by (column, y)

Column count recovers exactly on all 49 annotated pages, checked both ways: from
the NLS line geometry and, as a control, from the GT line geometry.

The same rule is applied to the ground-truth lines, so the two dumps can be read
side by side and any ordering convention cancels between them.

Text is emitted verbatim -- no case folding or Unicode normalisation -- because
these files are for reading, not for scoring.

Reads:
  data/gt_file_date_mapping.csv          GT page -> NLS issue folder / page id
  data/nls-data-spiritualistNewspaper/   NLS METS + ALTO
  data/gt_line_boxes.csv                 GT line boxes and text

Writes:
  data/ordered_text/nls/<page_id>.txt
  data/ordered_text/gt/<page_id>.txt
  data/ordered_text/sample/<folder>_p<order>_<file_id>.txt   with --sample

Usage:
    uv run scripts/build_ordered_text.py
    uv run scripts/build_ordered_text.py --sample 10
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas"]
# ///

import argparse
import glob
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

ALTO_NS = {"a": "http://www.loc.gov/standards/alto/v3/alto.xsd"}
METS_NS = {"mets": "http://www.loc.gov/METS/"}

ROOT = Path(__file__).resolve().parent.parent
NLS_ROOT = ROOT / "data" / "nls-data-spiritualistNewspaper"

# The GT run for issue 135908617 starts at the issue's *second* page, so its
# page_in_issue is one behind the METS ORDER. Every other issue starts at 1.
# Without this the seven pages 0018-0024 are joined to the wrong NLS file.
ORDER_OFFSET = {135908617: 1}


def page_order_map(folder: int) -> dict[int, str]:
    """METS ORDER (1-based position in issue) -> NLS base file id."""
    root = ET.parse(NLS_ROOT / str(folder) / f"{folder}-mets.xml").getroot()
    struct_map = root.find(".//mets:structMap", METS_NS)
    out = {}
    for div in struct_map.findall(".//mets:div[@TYPE='PAGE']", METS_NS):
        file_id = div.find("mets:fptr", METS_NS).get("FILEID")
        out[int(div.get("ORDER"))] = file_id.removeprefix("file_").rsplit(".", 1)[0]
    return out


def read_nls_lines(folder: int, file_id: str):
    """(x, y, width, text) per TextLine, in ALTO document order."""
    path = glob.glob(str(NLS_ROOT / str(folder) / "alto" / f"{file_id}*.xml"))[0]
    root = ET.parse(path).getroot()
    rows = []
    for line in root.findall(".//a:TextLine", ALTO_NS):
        text = " ".join(s.get("CONTENT", "") for s in line.findall("a:String", ALTO_NS)).strip()
        if text:
            rows.append(
                (float(line.get("HPOS")), float(line.get("VPOS")), float(line.get("WIDTH")), text)
            )
    return rows, Path(path).name


def column_centres(x: np.ndarray, w: np.ndarray, min_share: float = 0.04) -> np.ndarray:
    """Column origins from the modes of the line left-edge distribution.

    Justified setting makes most lines start exactly at their column's left
    edge, so the distribution is a few very sharp spikes. Peaks holding at least
    `min_share` of the lines are kept, then greedy non-max suppression drops any
    within half a column width of a taller one.

    An earlier version inferred the count as round(text_span / median_line_width).
    That agreed on all 49 annotated pages but broke on wider corpus samples: on
    pages with many short lines the median under-reads the column width and a
    3-column page scores 3.53, which rounds to 4.
    """
    median_w = np.median(w)
    bin_w = max(5.0, median_w * 0.05)
    bins = np.arange(x.min(), x.max() + bin_w + 1, bin_w)
    counts, _ = np.histogram(x, bins=bins)

    candidates = sorted(
        ((counts[i], bins[i]) for i in range(len(counts)) if counts[i] >= min_share * len(x)),
        reverse=True,
    )
    kept: list[float] = []
    for _, pos in candidates:
        if all(abs(pos - p) > 0.5 * median_w for p in kept):
            kept.append(pos)
    return np.sort(np.array(kept)) if kept else np.array([float(x.min())])


def reading_order(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Column index per line, and the line order that reads them column-major.

    Full-width spans (the masthead) sit at a column-1 left edge and the smallest
    y, so they sort to the front without needing a special case.
    """
    centres = column_centres(x, w)
    col = np.abs(x[:, None] - centres[None, :]).argmin(1)
    order = sorted(range(len(x)), key=lambda i: (col[i], y[i]))
    return order, len(centres), col


def dump(path: Path, header: list[str], order, col, texts) -> None:
    out, current = list(header), None
    for i in order:
        if col[i] != current:
            current = col[i]
            out.append(f"\n{'=' * 60}\n=== column {current + 1}\n{'=' * 60}\n")
        out.append(texts[i])
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_sample(out_root: Path, held_out: set[tuple[int, str]], n: int, seed: int) -> None:
    """Dump n random un-annotated corpus pages, to check the rule generalises.

    Sampled from every (folder, ORDER) the METS declares, minus the pages the
    ground truth covers -- those are already dumped against their GT.
    """
    rng = np.random.default_rng(seed)
    pool = []
    for folder_dir in sorted(NLS_ROOT.iterdir()):
        if not folder_dir.is_dir():
            continue
        folder = int(folder_dir.name)
        for order_no, file_id in page_order_map(folder).items():
            if (folder, file_id) in held_out:
                continue
            if glob.glob(str(folder_dir / "alto" / f"{file_id}*.xml")):
                pool.append((folder, order_no, file_id))

    picks = [pool[i] for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False)]
    rows = []
    for folder, order_no, file_id in sorted(picks):
        lines, alto_name = read_nls_lines(folder, file_id)
        if not lines:
            continue
        arr = np.array([(a, b, c) for a, b, c, _ in lines], float)
        texts = [t for *_, t in lines]
        order, k, col = reading_order(arr[:, 0], arr[:, 1], arr[:, 2])
        name = f"{folder}_p{order_no:02d}_{file_id}.txt"
        dump(
            out_root / "sample" / name,
            [
                f"# {folder} page {order_no}   NLS OCR (pdfalto), reading order reconstructed",
                f"# source: {folder}/alto/{alto_name}",
                f"# {len(lines)} lines, {k} columns detected",
            ],
            order,
            col,
            texts,
        )
        rows.append({"file": name, "folder": folder, "order": order_no,
                     "lines": len(lines), "cols": k})

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "sample_index.csv", index=False)
    print(f"\nsampled {len(df)} of {len(pool)} un-annotated corpus pages (seed {seed})")
    print(df.to_string(index=False))
    print("\ncolumns detected:", df.cols.value_counts().sort_index().to_dict())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="data/ordered_text")
    ap.add_argument("--sample", type=int, default=0,
                    help="also dump N random pages that have no ground truth")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_root = ROOT / args.output
    (out_root / "nls").mkdir(parents=True, exist_ok=True)
    (out_root / "gt").mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(ROOT / "data" / "gt_file_date_mapping.csv")
    gt_lines = pd.read_csv(ROOT / "data" / "gt_line_boxes.csv")
    order_maps = {f: page_order_map(f) for f in mapping.nls_folder.unique()}

    summary = []
    for row in mapping.itertuples():
        page = row.filename.removesuffix(".jpg")
        order_no = row.page_in_issue + ORDER_OFFSET.get(row.nls_folder, 0)
        file_id = order_maps[row.nls_folder][order_no]

        lines, alto_name = read_nls_lines(row.nls_folder, file_id)
        arr = np.array([(a, b, c) for a, b, c, _ in lines], float)
        texts = [t for *_, t in lines]
        order, k, col = reading_order(arr[:, 0], arr[:, 1], arr[:, 2])
        dump(
            out_root / "nls" / f"{page}.txt",
            [
                f"# {page}   NLS OCR (pdfalto), reading order reconstructed",
                f"# source: {row.nls_folder}/alto/{alto_name}   ORDER={order_no}",
                f"# {len(lines)} lines, {k} columns detected",
            ],
            order,
            col,
            texts,
        )

        g = gt_lines[gt_lines.page_id == page]
        gx, gy, gw = (g.x.to_numpy(float), g.y.to_numpy(float), g.width.to_numpy(float))
        gtexts = [str(t) for t in g.line_text]
        gorder, gk, gcol = reading_order(gx, gy, gw)
        dump(
            out_root / "gt" / f"{page}.txt",
            [
                f"# {page}   ground truth, same ordering rule",
                f"# {len(g)} lines, {gk} columns detected",
            ],
            gorder,
            gcol,
            gtexts,
        )
        summary.append({"page": page, "nls_folder": row.nls_folder, "nls_file": file_id,
                        "nls_lines": len(lines), "nls_cols": k,
                        "gt_lines": len(g), "gt_cols": gk})

    df = pd.DataFrame(summary)
    df.to_csv(out_root / "index.csv", index=False)
    print(f"wrote {len(df)} page pairs -> {out_root}")
    print(f"column count agrees between NLS and GT on {(df.nls_cols == df.gt_cols).sum()}/{len(df)} pages")

    if args.sample:
        (out_root / "sample").mkdir(parents=True, exist_ok=True)
        held_out = {(r.nls_folder, r.nls_file) for r in df.itertuples()}
        write_sample(out_root, held_out, args.sample, args.seed)


if __name__ == "__main__":
    main()
