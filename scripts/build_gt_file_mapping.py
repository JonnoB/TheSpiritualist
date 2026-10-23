#!/usr/bin/env python3
"""Build a file-level mapping from ground-truth SSU bbox image filenames to
NLS issue folders/pages, so GT polygons can be located against the NLS assets.

Reads:
  data/ground_truth_pages.csv       manually-verified files/date/pages ranges
  data/issue_date_mapping.csv       folder -> standardised_date, issue_number, etc.
  data/nls-data-spiritualistNewspaper/<folder>/<folder>-mets.xml
                                     to resolve page_in_issue -> NLS page file id

Writes:
  data/gt_file_date_mapping.csv, one row per ground-truth image file.
"""
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

NS = {"mets": "http://www.loc.gov/METS/"}

ROOT = Path(__file__).resolve().parent.parent
GT_PAGES_CSV = ROOT / "data" / "ground_truth_pages.csv"
ISSUE_DATE_CSV = ROOT / "data" / "issue_date_mapping.csv"
GT_BBOXES_CSV = ROOT / "data" / "spiritualist_gt_ssu_bboxes.csv"
NLS_ROOT = ROOT / "data" / "nls-data-spiritualistNewspaper"
OUT_CSV = ROOT / "data" / "gt_file_date_mapping.csv"


def parse_range(range_str):
    lo, hi = range_str.split("-")
    return int(lo), int(hi)


def load_issue_index():
    """standardised_date -> row dict, from issue_date_mapping.csv."""
    with ISSUE_DATE_CSV.open() as f:
        return {r["standardised_date"]: r for r in csv.DictReader(f)}


def load_annotated_filenames():
    with GT_BBOXES_CSV.open() as f:
        return {r["filename"] for r in csv.DictReader(f)}


def page_order_to_file_id(folder):
    """ORDER (1-based, position within issue) -> NLS base file id, from structMap."""
    mets_path = NLS_ROOT / folder / f"{folder}-mets.xml"
    root = ET.parse(mets_path).getroot()
    struct_map = root.find(".//mets:structMap", NS)
    mapping = {}
    for div in struct_map.findall(".//mets:div[@TYPE='PAGE']", NS):
        order = int(div.get("ORDER"))
        fptr = div.find("mets:fptr", NS)
        file_id = fptr.get("FILEID")  # e.g. "file_137375556.3"
        base_id = file_id.removeprefix("file_").rsplit(".", 1)[0]
        mapping[order] = base_id
    return mapping


def main():
    issue_index = load_issue_index()
    annotated = load_annotated_filenames()

    rows = []
    with GT_PAGES_CSV.open() as f:
        gt_rows = list(csv.DictReader(f))

    page_id_cache = {}

    for row in gt_rows:
        file_lo, file_hi = parse_range(row["files"])
        page_lo, page_hi = parse_range(row["pages"])
        n_files = file_hi - file_lo + 1
        n_pages = page_hi - page_lo + 1
        if n_files != n_pages:
            raise ValueError(f"files/pages count mismatch in row {row}")

        std_date = row["date"].replace("/", "-")
        issue = issue_index.get(std_date)
        if issue is None:
            raise ValueError(f"no NLS issue found for date {std_date} (row {row})")
        folder = issue["folder"]

        if folder not in page_id_cache:
            page_id_cache[folder] = page_order_to_file_id(folder)
        order_to_file_id = page_id_cache[folder]

        for offset in range(n_files):
            seq_num = file_lo + offset
            filename = f"{seq_num:04d}_p{seq_num:03d}.jpg"
            page_in_issue = offset + 1
            printed_page_number = page_lo + offset

            rows.append(
                {
                    "filename": filename,
                    "has_gt_annotations": filename in annotated,
                    "standardised_date": std_date,
                    "nls_folder": folder,
                    "issue_number": issue["issue_number"],
                    "publication_name": issue["publication_name"],
                    "page_in_issue": page_in_issue,
                    "printed_page_number": printed_page_number,
                    "nls_page_file_id": order_to_file_id.get(page_in_issue, ""),
                }
            )

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "has_gt_annotations",
                "standardised_date",
                "nls_folder",
                "issue_number",
                "publication_name",
                "page_in_issue",
                "printed_page_number",
                "nls_page_file_id",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    missing_annotations = [r["filename"] for r in rows if not r["has_gt_annotations"]]
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")
    if missing_annotations:
        print(f"NOTE: {len(missing_annotations)} files have no GT annotations: {missing_annotations}")

    annotated_not_mapped = annotated - {r["filename"] for r in rows}
    if annotated_not_mapped:
        print(f"WARNING: {len(annotated_not_mapped)} annotated files not covered by mapping: {sorted(annotated_not_mapped)}")


if __name__ == "__main__":
    main()
