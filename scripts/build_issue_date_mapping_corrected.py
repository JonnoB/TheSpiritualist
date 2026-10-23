#!/usr/bin/env python3
"""Build a CSV mapping NLS Spiritualist newspaper issue folders to their publication dates.

Reads every <folder>-mets.xml under data/nls-data-spiritualistNewspaper, pulls the
holdings mods:partName (e.g. "No.1, November 19th 1869"), parses it into a
standardised ISO date, and counts pages from the structMap.

##NOTE
There is an error in the orignal META data for file 238 which incorrectly states it is 
March 23rd 1877, this correction was made manually in the CSV output to reflect the correct date of March 16th 1877.

"""
import csv
import re
from pathlib import Path
from xml.etree import ElementTree as ET

NS = {
    "mets": "http://www.loc.gov/METS/",
    "mods": "http://www.loc.gov/mods/v3",
}

ROOT = Path(__file__).resolve().parent.parent / "data" / "nls-data-spiritualistNewspaper"
OUT_CSV = Path(__file__).resolve().parent.parent / "data" / "issue_date_mapping.csv"

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
# "No.1, November 19th 1869" / "No.40, November 15 1872" (ordinal suffix optional)
FULL_DATE_RE = re.compile(
    rf"No\.\s*(?P<num>\d+)\s*,\s*(?P<month>{MONTHS})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<year>\d{{4}})"
)
# "Volume 21, No.493, March 1882" (Psyche supplements: month + year only, no day)
MONTH_YEAR_RE = re.compile(
    rf"No\.\s*(?P<num>\d+)\s*,\s*(?P<month>{MONTHS})\s+(?P<year>\d{{4}})"
)

MONTH_TO_NUM = {name: i + 1 for i, name in enumerate(MONTHS.split("|"))}


def parse_part_name(part_name: str):
    """Return (issue_number, standardised_date, date_precision) parsed from partName."""
    m = FULL_DATE_RE.search(part_name)
    if m:
        month = MONTH_TO_NUM[m.group("month")]
        day = int(m.group("day"))
        year = int(m.group("year"))
        return m.group("num"), f"{year:04d}-{month:02d}-{day:02d}", "day"

    m = MONTH_YEAR_RE.search(part_name)
    if m:
        month = MONTH_TO_NUM[m.group("month")]
        year = int(m.group("year"))
        return m.group("num"), f"{year:04d}-{month:02d}", "month"

    return None, None, None


def get_publication_name(root):
    dmd = root.find(".//mets:dmdSec/mets:mdWrap[@LABEL='Bibliographic metadata']", NS)
    if dmd is None:
        return None
    title_info = dmd.find(".//mods:titleInfo", NS)
    if title_info is None:
        return None
    non_sort = title_info.find("mods:nonSort", NS)
    title = title_info.find("mods:title", NS)
    parts = []
    if non_sort is not None and non_sort.text:
        parts.append(non_sort.text.strip())
    if title is not None and title.text:
        parts.append(title.text.strip())
    return " ".join(parts) if parts else None


def get_part_name(root):
    for dmd in root.findall(".//mets:dmdSec/mets:mdWrap[@LABEL='Holdings metadata']", NS):
        part_name = dmd.find(".//mods:partName", NS)
        if part_name is not None and part_name.text:
            return part_name.text.strip()
    return None


def get_page_count(root):
    struct_map = root.find(".//mets:structMap", NS)
    if struct_map is None:
        return 0
    return len(struct_map.findall(".//mets:div[@TYPE='PAGE']", NS))


def main():
    rows = []
    mets_files = sorted(ROOT.glob("*/*-mets.xml"))
    for mets_path in mets_files:
        folder = mets_path.parent.name
        root = ET.parse(mets_path).getroot()

        part_name = get_part_name(root)
        publication_name = get_publication_name(root)
        page_count = get_page_count(root)

        issue_number, standardised_date, precision = (None, None, None)
        if part_name:
            issue_number, standardised_date, precision = parse_part_name(part_name)

        rows.append(
            {
                "folder": folder,
                "original_string": part_name or "",
                "standardised_date": standardised_date or "",
                "date_precision": precision or "",
                "issue_number": issue_number or "",
                "publication_name": publication_name or "",
                "number_of_pages": page_count,
            }
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "folder",
                "original_string",
                "standardised_date",
                "date_precision",
                "issue_number",
                "publication_name",
                "number_of_pages",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    unparsed = [r["folder"] for r in rows if not r["standardised_date"]]
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")
    if unparsed:
        print(f"WARNING: {len(unparsed)} folders had no parseable date: {unparsed}")


if __name__ == "__main__":
    main()
