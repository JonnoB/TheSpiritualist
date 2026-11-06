"""Split the ground-truth regions into paragraphs and cut paragraph crops at each DPI.

The original GT crops are whole column segments, several times longer than the
regions the production parser cuts, so close to half of them exceed the OCR
models' input limits at 300 DPI against ~3% of production regions. Paragraph
crops built from the GT itself come much closer to the parser's sizes while
keeping the reference text exact: every crop is a run of whole GT lines, and its
text is those lines' `line_text`. No parser is involved, so error measured on
these crops is OCR error alone.

With the default rule and no row cap, 2.6% of paragraphs exceed a 1,288 px
input limit at 300 DPI (2.0% over 1,540 px), against 2.8% (1.8%) for the
production parser's regions. The excess is whole-column paragraphs set with no
typographic break, and spanning headings that are wide rather than tall.
`--max-rows N` splits any paragraph longer than N rows into near-equal pieces
at row boundaries, should a lower share be wanted; it never cuts a line.

Segmentation, per SSU in data/gt_line_boxes.csv:

1. Lines sitting side by side on one baseline (vertical overlap > half the
   shorter line *and* no horizontal overlap, e.g. "No. 7." beside "VoL. I.", a
   signature beside its closing line, table cells) are merged into one visual
   row, in x order. Requiring horizontal separation matters: in tightly leaded
   type, consecutive lines' boxes overlap vertically by more than half a line,
   and vertical overlap alone would merge stacked lines.
2. Rows are sorted top to bottom. The SSU's margins are the 10th percentile of
   its rows' left edges and the 90th percentile of their right edges, so a
   single row overhanging the justified edge (hyphens, a stray mark) does not
   make every other row look indented or short. Its line height is the median
   row height.
3. A paragraph starts at row i when row i-1 is *short* (ends more than
   SHORT line-heights before the right margin), and, under the default rule
   `both`, row i is also *indented* (starts more than INDENT line-heights after
   the left margin). Rule `short` drops the indent requirement. Indentation on
   its own is not a usable signal: left-edge jitter and opening quotation marks
   make ~22% of rows look indented, against ~8% true paragraph starts.
4. A paragraph also starts after a vertical gap of more than GAP line-heights.
   Body type is set solid, so this never fires inside running text; it fires
   where an SSU is not contiguous in its column (another SSU's lines sit
   between two runs of its rows), which would otherwise put the other SSU's
   lines inside the crop.
5. Apart from gaps, SSUs with fewer than three rows are kept whole; their
   margins are not reliable enough to split on.
6. Single-row paragraphs are merged into a neighbour (unless
   `--keep-orphans`): within the SSU, an SSU's first paragraph merges down
   and any other merges up, never across a gap break; a row still alone (most
   are SSUs that are one row: running heads, section labels, one-line
   paragraph tails) joins the paragraph of another SSU directly above or below
   it in the same column, if no other line lies between them. A crop's
   reference is every GT line inside it, so crossing an SSU boundary does not
   affect scoring.
7. Regions in data/masthead_boxes_corrected.csv (the front-page mastheads,
   whose decorative titles the ALTO line boxes only partly cover) override
   all of the above: the lines inside each corrected box form one crop at
   exactly that box.
8. Optionally (`--max-rows`), paragraphs longer than N rows are split into
   ceil(rows / N) near-equal pieces.

Each paragraph's crop is the envelope of its own lines, padded by PAD
line-heights on every side, with each side clipped to half the gap to the
nearest line outside the paragraph: the neighbouring column across the gutter,
a heading above, the next paragraph below. Where that line's box overlaps the
paragraph's (tight leading), the edge moves to the middle of the overlap, by
at most MAX_INSET line-heights. Columns sit ~20 px apart at 300 DPI,
so unclipped padding would let slivers of the neighbouring column into the
crop, and its characters would be scored as OCR insertions. Crops are cut from
the 300-DPI page images the line boxes are defined against, then downsampled
with LANCZOS to each DPI level exactly as build_dpi_variants.py does.

The manifest keeps the DPI-variant schema (crop_path, custom_id, page_id,
ssu_id, dpi, gt_text, resized_w, resized_h), so build_selfconsistency_manifest.py,
build_batch.py and the analysis notebooks take it unchanged. custom_id is
`<page_id>_<ssu_id>_p<NN>_dpi<N>`.

Usage:
    uv run scripts/experiments/dpi/build_gt_paragraphs.py [OPTIONS]

Options:
    --lines PATH          GT line boxes (default: data/gt_line_boxes.csv)
    --images PATH         300-DPI page images (default: data/spiritualist_images_original)
    --output PATH         Output directory (default: data/gt_paragraphs)
    --rule {both,short}   Paragraph-start rule (default: both)
    --max-rows N          Split paragraphs longer than N rows (default: no limit)
    --keep-orphans        Do not merge single-row paragraphs into a neighbour
    --overrides PATH      Hand-corrected region boxes (default: data/masthead_boxes_corrected.csv;
                          pass "none" to ignore)
    --dpi-levels N [N ...]  DPI levels (default: 100 120 140 160 200 240 300)
    --colour MODE         'grey' converts to L, as production crops are; 'rgb' keeps the
                          scan's channels (default: grey)
    --force               Overwrite an existing build

Outputs, in --output:
    manifest.csv      one row per crop per DPI (the file batches are built from)
    paragraphs.csv    one row per paragraph: geometry at 300 DPI and the row
                      indices of data/gt_line_boxes.csv it was built from
    crops/            the PNGs
    build_info.json   provenance: input checksums, settings, git commit, counts

The build stops (non-zero exit) unless every GT line on a built page lands in
exactly one crop with its text unchanged, and it refuses to replace an existing
build without --force, since batches are matched to crops by custom_id.
"""
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "Pillow", "tqdm"]
# ///

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

NATIVE_DPI = 300
INDENT = 0.6  # line-heights from the left margin that count as indented
SHORT = 2.0  # line-heights short of the right margin that count as a short line
PAD = 0.3  # line-heights of padding around a paragraph, before clipping
MAX_INSET = 0.5  # line-heights an edge may move inward to split an overlap
GAP = 1.0  # line-heights of vertical gap that always starts a paragraph
MIN_ROWS_TO_SPLIT = 3
DEFAULT_DPI_LEVELS = [100, 120, 140, 160, 200, 240, 300]


def merge_rows(lines: pd.DataFrame) -> pd.DataFrame:
    """Merge one SSU's side-by-side lines into visual rows, top to bottom."""
    lines = lines.assign(bottom=lines.y + lines.height, right=lines.x + lines.width).sort_values("y")
    rows, cur = [], []
    for ln in lines.itertuples():
        if cur:
            top = min(c.y for c in cur)
            bot = max(c.bottom for c in cur)
            overlap = min(bot, ln.bottom) - max(top, ln.y)
            beside = all(ln.x >= c.right or ln.right <= c.x for c in cur)
            if beside and overlap > 0.5 * min(bot - top, ln.height):
                cur.append(ln)
                continue
            rows.append(cur)
        cur = [ln]
    if cur:
        rows.append(cur)
    return pd.DataFrame(
        [
            {
                "x": min(c.x for c in r),
                "y": min(c.y for c in r),
                "right": max(c.right for c in r),
                "bottom": max(c.bottom for c in r),
                "text": " ".join(str(c.line_text) for c in sorted(r, key=lambda c: c.x)),
                "members": [c.Index for c in r],
            }
            for r in rows
        ]
    )


def paragraph_starts(rows: pd.DataFrame, rule: str = "both") -> np.ndarray:
    """Boolean per row: does a new paragraph start here? Row 0 always does."""
    lh = float((rows.bottom - rows.y).median())
    starts = ((rows.y - rows.bottom.shift()) > GAP * lh).to_numpy().copy()
    starts[0] = True
    if len(rows) < MIN_ROWS_TO_SPLIT:
        return starts
    indented = (rows.x - rows.x.quantile(0.1)) > INDENT * lh
    short = (rows.right.quantile(0.9) - rows.right) > SHORT * lh
    prev_short = short.shift(fill_value=False).to_numpy()
    starts |= prev_short & (indented.to_numpy() if rule == "both" else True)
    return starts


def cap_rows(para: np.ndarray, max_rows: int) -> np.ndarray:
    """Renumber paragraphs so none has more than max_rows rows, splitting each
    long one into near-equal consecutive pieces."""
    out, nxt = np.empty_like(para), 0
    for p in np.unique(para):
        idx = np.where(para == p)[0]
        n_pieces = -(-len(idx) // max_rows)
        out[idx] = nxt + (np.arange(len(idx)) * n_pieces) // len(idx)
        nxt += n_pieces
    return out


def padded_box(box: tuple, others: pd.DataFrame, pad: float, max_inset: float) -> tuple:
    """Pad (left, top, right, bottom) by `pad`, each side clipped to half the
    gap to the nearest line in `others` on that side.

    Each other line is assigned to one side: the axis along which it is
    further from the box (left/right if separated more horizontally, else
    above/below), then the side its centre is on. The gap can be negative: in
    tightly leaded type one line's descenders reach below the next line's
    ascenders, so their boxes overlap, and the edge moves inward to the middle
    of the overlap, by at most `max_inset`. A line overlapping deeper than that
    is inside the paragraph's own extent and no rectangle can exclude it.
    """
    left, top, right, bottom = box
    cx = (others.x + others.right) / 2
    cy = (others.y + others.bottom) / 2
    sep_x = np.maximum(others.x - right, left - others.right)
    sep_y = np.maximum(others.y - bottom, top - others.bottom)
    horizontal = sep_x >= sep_y
    box_cx, box_cy = (left + right) / 2, (top + bottom) / 2

    def clip(gaps):
        return max(-max_inset, min(pad, gaps.min() / 2)) if len(gaps) else pad

    return (
        int(max(0, left - clip(left - others.right[horizontal & (cx < box_cx)]))),
        int(max(0, top - clip(top - others.bottom[~horizontal & (cy < box_cy)]))),
        int(right + clip(others.x[horizontal & (cx > box_cx)] - right)),
        int(bottom + clip(others.y[~horizontal & (cy > box_cy)] - bottom)),
    )


def absorb_orphans(para: np.ndarray, gap_before: np.ndarray) -> np.ndarray:
    """Merge single-row paragraphs into a neighbour within the same SSU.

    An SSU's first paragraph merges down (a heading belongs with the text it
    introduces; a paragraph tail continued from the previous column sits on top
    of the next paragraph); any other merges up (a verse line, a signature, the
    first line of a paragraph continued in the next column). A merge never
    crosses a gap break, which may have another SSU's lines inside it.
    """
    groups = [list(np.where(para == p)[0]) for p in np.unique(para)]
    k = 0
    while k < len(groups):
        if len(groups) > 1 and len(groups[k]) == 1:
            up = k > 0 and not gap_before[groups[k][0]]
            down = k + 1 < len(groups) and not gap_before[groups[k + 1][0]]
            target = (k + 1 if down else k - 1 if up else None) if k == 0 else (k - 1 if up else k + 1 if down else None)
            if target is not None:
                groups[target] = sorted(groups[target] + groups[k])
                del groups[k]
                k = 0
                continue
        k += 1
    out = np.empty_like(para)
    for g, idx in enumerate(groups):
        out[idx] = g
    return out


def absorb_lone_rows(paras: list[dict], page_lines: dict) -> list[dict]:
    """Merge paragraphs still one row long into a vertically adjacent paragraph
    of another SSU on the same page.

    These are mostly SSUs that are a single row (a running head, a section
    label, a one-line paragraph tail). For OCR scoring an SSU boundary does not
    matter, since a crop's reference is every GT line inside it, so the row
    joins the nearest paragraph that lies within GAP line-heights above or
    below and whose width contains the row's (within a line-height), so the
    merge never widens a crop into the next column. The merge is skipped if the
    combined envelope would hold the centre of any line belonging to neither
    paragraph. Rows with no such neighbour stay as they are.
    """

    def envelope(r):
        return r.x.min(), r.y.min(), r.right.max(), r.bottom.max()

    alive = list(range(len(paras)))
    for i in range(len(paras)):
        a = paras[i]
        if i not in alive or len(a["rows"]) != 1 or "fixed" in a:
            continue
        ax0, ay0, ax1, ay1 = envelope(a["rows"])
        best, best_gap = None, None
        for j in alive:
            b = paras[j]
            if j == i or b["page_id"] != a["page_id"] or "fixed" in b:
                continue
            bx0, by0, bx1, by1 = envelope(b["rows"])
            lh = min(a["lh"], b["lh"])
            if ax0 < bx0 - lh or ax1 > bx1 + lh:
                continue
            gap = by0 - ay1 if by0 >= ay0 else ay0 - by1
            if not (-MAX_INSET * lh <= gap <= GAP * lh):
                continue
            # No line of any other paragraph may sit inside the merged envelope.
            mx0, my0, mx1, my1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
            members = {i for r in (a["rows"], b["rows"]) for m in r.members for i in m}
            others = page_lines[a["page_id"]].drop(list(members))
            ocx, ocy = (others.x + others.right) / 2, (others.y + others.bottom) / 2
            if ((ocx > mx0) & (ocx < mx1) & (ocy > my0) & (ocy < my1)).any():
                continue
            if best is None or gap < best_gap:
                best, best_gap = j, gap
        if best is not None:
            b = paras[best]
            b["rows"] = pd.concat([b["rows"], a["rows"]]).sort_values("y")
            b["absorbed"] = b.get("absorbed", []) + [a["ssu_id"]] + a.get("absorbed", [])
            alive.remove(i)
    return [paras[i] for i in alive]


def apply_box_overrides(lines: pd.DataFrame, overrides: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """Regroup the lines inside each hand-corrected box into one fixed region.

    data/masthead_boxes_corrected.csv holds a corrected box for each issue's
    front-page masthead, whose decorative title the ALTO line box captures only
    in part (on page 1 the title's box starts ~230 px below its ascenders).
    Every line whose centre falls inside a corrected box is reassigned to that
    box's ssu_id, and the region is cropped to exactly the corrected box. The
    boxes were drawn on the same 300-DPI page images, so they apply directly.
    Returns the relabelled lines and {(page_id, ssu_id): (x0, y0, x1, y1)}.
    """
    fixed = {}
    if overrides is None:
        return lines, fixed
    lines = lines.copy()
    cx, cy = (lines.x + lines.right) / 2, (lines.y + lines.bottom) / 2
    for o in overrides.itertuples(index=False):
        inside = (lines.page_id == o.page_id) & (cx > o.x) & (cx < o.x + o.width) & (cy > o.y) & (cy < o.y + o.height)
        lines.loc[inside, "ssu_id"] = o.ssu_id
        fixed[(o.page_id, o.ssu_id)] = (int(o.x), int(o.y), int(o.x + o.width), int(o.y + o.height))
    return lines, fixed


def segment(
    lines: pd.DataFrame,
    rule: str = "both",
    max_rows: int | None = None,
    merge_orphans: bool = True,
    overrides: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per paragraph across every SSU: geometry, text and diagnostics.

    `lines` is data/gt_line_boxes.csv (or a subset). Crop boxes are in the
    300-DPI page frame the line boxes are defined against. `overrides` is
    data/masthead_boxes_corrected.csv (see apply_box_overrides); an overridden
    region is one crop at exactly its corrected box, never split or merged.
    """
    lines = lines.assign(bottom=lines.y + lines.height, right=lines.x + lines.width)
    lines, fixed = apply_box_overrides(lines, overrides)
    page_lines = dict(tuple(lines.groupby("page_id")))
    paras = []
    for (page_id, ssu_id), g in lines.groupby(["page_id", "ssu_id"], sort=False):
        rows = merge_rows(g)
        lh = float((rows.bottom - rows.y).median())
        if (page_id, ssu_id) in fixed:
            rows["para"] = 0
            paras.append(
                {"page_id": page_id, "filename": g.filename.iloc[0], "ssu_id": ssu_id, "para": 0, "rows": rows, "lh": lh, "fixed": fixed[(page_id, ssu_id)]}
            )
            continue
        starts = paragraph_starts(rows, rule)
        rows["para"] = np.cumsum(starts) - 1
        if merge_orphans:
            gap_before = ((rows.y - rows.bottom.shift()) > GAP * lh).to_numpy()
            rows["para"] = absorb_orphans(rows.para.to_numpy(), gap_before)
        if max_rows:
            rows["para"] = cap_rows(rows.para.to_numpy(), max_rows)
        for p, pr in rows.groupby("para"):
            paras.append(
                {"page_id": page_id, "filename": g.filename.iloc[0], "ssu_id": ssu_id, "para": int(p), "rows": pr, "lh": lh}
            )
    if merge_orphans:
        paras = absorb_lone_rows(paras, page_lines)

    out = []
    for a in paras:
        pr, lh = a["rows"], a["lh"]
        members = [i for m in pr.members for i in m]
        x0, y0, x1, y1 = a.get("fixed") or padded_box(
            (pr.x.min(), pr.y.min(), pr.right.max(), pr.bottom.max()),
            page_lines[a["page_id"]].drop(members),
            PAD * lh,
            MAX_INSET * lh,
        )
        out.append(
            {
                "page_id": a["page_id"],
                "filename": a["filename"],
                "ssu_id": a["ssu_id"],
                "para": a["para"],
                "n_rows": len(pr),
                "absorbed_ssus": ";".join(a.get("absorbed", [])),
                "line_height": lh,
                "x0": x0,
                "x1": x1,
                "y0": y0,
                "y1": y1,
                "gt_text": "\n".join(pr.text),
                "line_ids": members,
            }
        )
    df = pd.DataFrame(out)
    df["long_side"] = np.maximum(df.x1 - df.x0, df.y1 - df.y0)
    return df


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(paras: pd.DataFrame, lines: pd.DataFrame, overrides: pd.DataFrame | None) -> None:
    """Stop the build if the crops no longer account for the GT exactly.

    Every GT line on a built page must be in exactly one crop, the crops'
    text must hold the same characters as those lines, every override must have
    produced its region, and crop ids must be unique. Any failure here means
    the reference text would not match what is in the crops.
    """
    built = lines[lines.page_id.isin(paras.page_id.unique())]
    ids = [i for ids in paras.line_ids for i in ids]
    if len(ids) != len(set(ids)):
        raise SystemExit("CHECK FAILED: a GT line is in more than one crop")
    if set(ids) != set(built.index):
        raise SystemExit(f"CHECK FAILED: {len(set(built.index) - set(ids))} GT line(s) are in no crop")
    chars = lambda t: len("".join(str(t).split()))
    if paras.gt_text.map(chars).sum() != built.line_text.map(chars).sum():
        raise SystemExit("CHECK FAILED: crop text does not hold the same characters as the GT lines")
    keys = paras.page_id + "_" + paras.ssu_id + "_" + paras.para.astype(str)
    if keys.duplicated().any():
        raise SystemExit(f"CHECK FAILED: duplicate crop ids, e.g. {keys[keys.duplicated()].iloc[0]}")
    if overrides is not None:
        built_pages, have = set(paras.page_id), set(zip(paras.page_id, paras.ssu_id))
        lost = sorted(k for k in zip(overrides.page_id, overrides.ssu_id) if k[0] in built_pages and k not in have)
        if lost:
            raise SystemExit(f"CHECK FAILED: override region(s) {lost} produced no crop")


def main():
    from PIL import Image
    from tqdm import tqdm

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lines", default="data/gt_line_boxes.csv")
    parser.add_argument("--images", default="data/spiritualist_images_original")
    parser.add_argument("--output", default="data/gt_paragraphs")
    parser.add_argument("--rule", choices=["both", "short"], default="both")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--keep-orphans", action="store_true")
    parser.add_argument("--overrides", default="data/masthead_boxes_corrected.csv")
    parser.add_argument("--dpi-levels", type=int, nargs="+", default=DEFAULT_DPI_LEVELS)
    parser.add_argument("--colour", choices=["grey", "rgb"], default="grey",
                        help="'grey' converts to L, as production crops are; 'rgb' keeps the scan's channels")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing build")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.parent.parent
    out_dir = project_root / args.output
    crop_dir = out_dir / "crops"
    # Batches are submitted against these crops' custom_ids and scored against
    # their gt_text. Rebuilding under them would silently pair OCR output with
    # a different crop or reference, so an existing build is never replaced
    # without --force.
    if (out_dir / "build_info.json").exists() and not args.force:
        raise SystemExit(
            f"{out_dir} already holds a build (see build_info.json). If no batch has been "
            "submitted against it, or you mean to rerun those batches, pass --force."
        )
    if crop_dir.exists():
        shutil.rmtree(crop_dir)
    crop_dir.mkdir(parents=True)

    lines_path = project_root / args.lines
    lines = pd.read_csv(lines_path)
    overrides_path = None if args.overrides == "none" else project_root / args.overrides
    overrides = None if overrides_path is None else pd.read_csv(overrides_path)
    paras = segment(lines, args.rule, args.max_rows, not args.keep_orphans, overrides)
    missing = sorted(f for f in paras.filename.unique() if not (project_root / args.images / f).exists())
    if missing:
        print(f"Warning: no page image for {missing}; their paragraphs are skipped.")
        paras = paras[~paras.filename.isin(missing)]
    check(paras, lines, overrides)
    paras.assign(line_ids=paras.line_ids.map(lambda ids: ";".join(map(str, sorted(ids))))).drop(
        columns="gt_text"
    ).to_csv(out_dir / "paragraphs.csv", index=False)

    rows = []
    for page, g in tqdm(paras.groupby("filename"), desc="Cutting paragraph crops"):
        img = Image.open(project_root / args.images / page).convert("L" if args.colour == "grey" else "RGB")
        for r in g.itertuples(index=False):
            native = img.crop((r.x0, r.y0, min(r.x1, img.width), min(r.y1, img.height)))
            for dpi in args.dpi_levels:
                scale = dpi / NATIVE_DPI
                crop = (
                    native.resize((max(1, round(native.width * scale)), max(1, round(native.height * scale))), Image.LANCZOS)
                    if scale < 1.0
                    else native
                )
                custom_id = f"{r.page_id}_{r.ssu_id}_p{r.para:02d}_dpi{dpi}"
                path = crop_dir / f"{custom_id}.png"
                crop.save(path, format="PNG")
                rows.append(
                    {
                        "crop_path": str(path.relative_to(project_root)),
                        "custom_id": custom_id,
                        "page_id": r.page_id,
                        "ssu_id": r.ssu_id,
                        "dpi": dpi,
                        "gt_text": r.gt_text,
                        "resized_w": crop.width,
                        "resized_h": crop.height,
                        "para": r.para,
                        "n_rows": r.n_rows,
                    }
                )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    info = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "script": str(Path(__file__).relative_to(project_root)),
        "settings": {
            "rule": args.rule,
            "max_rows": args.max_rows,
            "merge_orphans": not args.keep_orphans,
            "dpi_levels": args.dpi_levels,
            "colour": args.colour,
            "indent": INDENT,
            "short": SHORT,
            "gap": GAP,
            "pad": PAD,
            "max_inset": MAX_INSET,
        },
        "inputs": {
            str(lines_path.relative_to(project_root)): sha256(lines_path),
            **({str(overrides_path.relative_to(project_root)): sha256(overrides_path)} if overrides_path else {}),
            "images": args.images,
        },
        "skipped_pages_without_image": missing,
        "counts": {
            "pages": int(paras.page_id.nunique()),
            "paragraphs": len(paras),
            "crops": len(manifest),
            "gt_lines": int(sum(len(i) for i in paras.line_ids)),
            "single_row_paragraphs": int((paras.n_rows == 1).sum()),
            "pct_over_1288px_at_300dpi": round(100 * float((paras.long_side > 1288).mean()), 2),
            "pct_over_1540px_at_300dpi": round(100 * float((paras.long_side > 1540).mean()), 2),
        },
        "checks_passed": ["each GT line in exactly one crop", "crop text = GT line text", "unique crop ids", "all overrides applied"],
    }
    (out_dir / "build_info.json").write_text(json.dumps(info, indent=2))

    print(
        f"Rule '{args.rule}', max rows {args.max_rows or 'none'}: {len(paras)} paragraphs "
        f"on {paras.page_id.nunique()} pages -> {len(manifest)} crops at DPI {args.dpi_levels}"
    )
    print(
        f"  long side @300: median {paras.long_side.median():.0f}px, p90 {paras.long_side.quantile(0.9):.0f}px; "
        f"over 1288px: {info['counts']['pct_over_1288px_at_300dpi']}%, over 1540px: {info['counts']['pct_over_1540px_at_300dpi']}%"
    )
    print(f"  checks passed: {', '.join(info['checks_passed'])}")
    print(f"Manifest: {out_dir / 'manifest.csv'}  Provenance: {out_dir / 'build_info.json'}")


if __name__ == "__main__":
    main()
