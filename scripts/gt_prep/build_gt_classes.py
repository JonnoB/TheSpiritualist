"""Tag the GT lines with the hand-labelled region classes, and build class units.

The class labels were drawn in Labelbox on the 120 DPI page images (992x1403)
as deliberately oversized boxes: a GT line takes the class of the box its
centre falls in. Where a centre is in two boxes the smaller box wins (a header
box drawn inside a big text box), and a centre in no box takes the nearest box
on its page (the index letters beside the two tables on 0044_p044 sit just
outside them).

A class unit is a run of consecutive lines of one class within one SSU of
data/gt_line_boxes.csv, so an article SSU splits into its headline and its
body. Each unit's box is its lines' envelope, except that lines inside a
corrected front-page masthead box (data/masthead_boxes_corrected.csv) form one
unit at exactly that box, as in build_gt_paragraphs.py. Units are what the
class-level MOTe in notebooks/mote_mask2former.py paints as GT.

Class names are kept as labelled (text, header, masthead, advert, other,
table); mapping them onto the parser's taxonomy is left to the notebook.

Outputs, all at 300 DPI (2479x3508):
    data/gt_class_regions.csv   the Labelbox boxes, one row per box
    data/gt_line_classes.csv    one row per row of gt_line_boxes.csv (same order)
    data/gt_class_units.csv     one row per class unit

Usage:
    uv run scripts/gt_prep/build_gt_classes.py [OPTIONS]

Options:
    --labels PATH      Labelbox export (default: data/spiritualist_class_labels.ndjson)
    --lines PATH       GT line boxes (default: data/gt_line_boxes.csv)
    --overrides PATH   Corrected masthead boxes (default: data/masthead_boxes_corrected.csv)
"""
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "pandas"]
# ///

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Frame the GT line boxes are recorded in (spiritualist_images_original).
PAGE_W, PAGE_H = 2479, 3508


def load_regions(path: Path) -> pd.DataFrame:
    """Labelbox boxes scaled from the labelled image to the GT frame."""
    rows = []
    for line in path.open():
        if not line.strip():
            continue
        r = json.loads(line)
        page_id = Path(r["data_row"]["external_id"]).stem
        sx = PAGE_W / r["media_attributes"]["width"]
        sy = PAGE_H / r["media_attributes"]["height"]
        for project in r["projects"].values():
            for label in project["labels"]:
                for obj in label["annotations"]["objects"]:
                    b = obj["bounding_box"]
                    rows.append({
                        "page_id": page_id,
                        "class": obj["name"],
                        "x": b["left"] * sx,
                        "y": b["top"] * sy,
                        "width": b["width"] * sx,
                        "height": b["height"] * sy,
                    })
    return pd.DataFrame(rows).round(1)


def assign_lines(lines: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    """Class of each line by its centre: smallest containing box, else nearest box."""
    cx = (lines.x + lines.width / 2).to_numpy()
    cy = (lines.y + lines.height / 2).to_numpy()
    cls = np.full(len(lines), None, dtype=object)
    how = np.full(len(lines), None, dtype=object)
    for page_id, idx in lines.groupby("page_id").indices.items():
        reg = regions[regions.page_id == page_id]
        if reg.empty:
            continue
        x0, y0 = reg.x.to_numpy(), reg.y.to_numpy()
        x1, y1 = x0 + reg.width.to_numpy(), y0 + reg.height.to_numpy()
        area = reg.width.to_numpy() * reg.height.to_numpy()
        names = reg["class"].to_numpy()
        for i in idx:
            inside = (x0 <= cx[i]) & (cx[i] <= x1) & (y0 <= cy[i]) & (cy[i] <= y1)
            if inside.any():
                hit = np.flatnonzero(inside)
                cls[i] = names[hit[np.argmin(area[hit])]]
                how[i] = "centre" if len(hit) == 1 else "smallest"
            else:
                # Distance from the centre to each box (0 inside it).
                dx = np.maximum(np.maximum(x0 - cx[i], cx[i] - x1), 0)
                dy = np.maximum(np.maximum(y0 - cy[i], cy[i] - y1), 0)
                cls[i] = names[np.argmin(np.hypot(dx, dy))]
                how[i] = "nearest"
    return pd.DataFrame({
        "line_idx": lines.index,
        "page_id": lines.page_id,
        "ssu_id": lines.ssu_id,
        "class": cls,
        "assigned_by": how,
    })


def build_units(lines: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Runs of consecutive same-class lines within an SSU, as envelope boxes."""
    lines = lines.dropna(subset=["class"]).copy()
    lines["n_chars"] = lines.line_text.fillna("").str.len()

    # Lines inside a corrected masthead box are one unit at that box.
    lines["override"] = -1
    for k, o in enumerate(overrides.itertuples()):
        cx = lines.x + lines.width / 2
        cy = lines.y + lines.height / 2
        inside = (
            (lines.page_id == o.page_id)
            & cx.between(o.x, o.x + o.width)
            & cy.between(o.y, o.y + o.height)
        )
        lines.loc[inside, "override"] = k

    units = []
    for k, o in enumerate(overrides.itertuples()):
        g = lines[lines.override == k]
        if g.empty:
            continue
        units.append({
            "page_id": o.page_id, "ssu_id": "masthead_corrected", "class": "masthead",
            "x": o.x, "y": o.y, "width": o.width, "height": o.height,
            "n_lines": len(g), "n_chars": int(g.n_chars.sum()),
            "line_ids": ";".join(map(str, g.index)),
        })

    rest = lines[lines.override < 0]
    for (page_id, ssu_id), g in rest.groupby(["page_id", "ssu_id"], sort=False):
        run = (g["class"] != g["class"].shift()).cumsum()
        for _, r in g.groupby(run, sort=False):
            x0, y0 = r.x.min(), r.y.min()
            units.append({
                "page_id": page_id, "ssu_id": ssu_id, "class": r["class"].iloc[0],
                "x": x0, "y": y0,
                "width": (r.x + r.width).max() - x0, "height": (r.y + r.height).max() - y0,
                "n_lines": len(r), "n_chars": int(r.n_chars.sum()),
                "line_ids": ";".join(map(str, r.index)),
            })

    units = pd.DataFrame(units).sort_values(["page_id", "y", "x"], ignore_index=True)
    units.insert(1, "unit_id", units.groupby("page_id").cumcount())
    return units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/spiritualist_class_labels.ndjson")
    parser.add_argument("--lines", default="data/gt_line_boxes.csv")
    parser.add_argument("--overrides", default="data/masthead_boxes_corrected.csv")
    args = parser.parse_args()

    root = Path(__file__).parent.parent.parent
    regions = load_regions(root / args.labels)
    lines = pd.read_csv(root / args.lines)
    overrides = pd.read_csv(root / args.overrides)
    assert (lines.image_width == PAGE_W).all() and (lines.image_height == PAGE_H).all()

    line_classes = assign_lines(lines, regions)
    lines["class"] = line_classes["class"].to_numpy()
    units = build_units(lines, overrides)

    regions.to_csv(root / "data/gt_class_regions.csv", index=False)
    line_classes.to_csv(root / "data/gt_line_classes.csv", index=False)
    units.to_csv(root / "data/gt_class_units.csv", index=False)

    no_labels = sorted(set(lines.page_id) - set(regions.page_id))
    no_lines = sorted(set(regions.page_id) - set(lines.page_id))
    print(f"{len(regions)} label boxes on {regions.page_id.nunique()} pages")
    print(f"GT pages without labels (lines left unclassed): {no_labels}")
    print(f"labelled pages without GT lines (ignored): {no_lines}")
    print("\nlines by assignment:")
    print(line_classes.assigned_by.value_counts(dropna=False).to_string())
    print("\nlines by class:")
    print(line_classes["class"].value_counts(dropna=False).to_string())
    print(f"\n{len(units)} units from {lines.groupby(['page_id', 'ssu_id']).ngroups} SSUs:")
    print(units.groupby("class").agg(units=("unit_id", "size"), lines=("n_lines", "sum"),
                                     chars=("n_chars", "sum")).to_string())


if __name__ == "__main__":
    main()
