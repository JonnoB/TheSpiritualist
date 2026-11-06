"""Run with: uv run --with pytest --with numpy --with scipy --with pandas --with pillow \\
--with pycocotools --with tqdm pytest tests/test_mask_crops.py"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "pipeline"))
import build_mask_crops_240 as crops  # noqa: E402

H, W = 1000, 700


def record(mask, label, confidence):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {
        "image_width": W,
        "image_height": H,
        "rle": {"size": [H, W], "counts": rle["counts"].decode("ascii")},
        "class": label,
        "confidence": confidence,
    }


def box(x, y):
    mask = np.zeros((H, W), dtype=bool)
    mask[y[0] : y[1], x[0] : x[1]] = True
    return mask


def test_breaching_region_gets_one_row_and_crop_per_piece(tmp_path, monkeypatch):
    monkeypatch.setattr(crops, "PROJECT_ROOT", tmp_path)
    pixels = np.full((H, W), 200, dtype=np.uint8)
    pixels[:, 370:] = 100  # the right column is darker, so a crop shows where it came from
    Image.fromarray(pixels).save(tmp_path / "page.png")

    left, right = (50, 330), (370, 650)
    joined = box(left, (400, 450)) | box(right, (420, 470))
    masks = [box(left, (100, 390)), box(right, (100, 410)), joined, box(left, (460, 800)), box(right, (480, 800))]
    records = [record(mask, "text", 0.7) for mask in masks]
    records[2]["confidence"] = None  # regions added by column fill have no score
    page = {
        "page_id": "1", "filename": "1.png", "issue_folder": "issue", "raw_path": "page.png",
        "raw_w": W, "raw_h": H, "raw_dpi": 240, "page_w": W, "page_h": H, "x_stretch": 1.0, "y_stretch": 1.0,
    }

    rows = crops.build_page((page, records))

    assert [row["read_order"] for row in rows] == list(range(6))
    assert [row["source_region"] for row in rows] == [0, 2, 3, 1, 2, 4]
    assert [row["is_piece"] for row in rows] == [False, True, False, False, True, False]
    assert len({row["custom_id"] for row in rows}) == 6

    first, second = [row for row in rows if row["is_piece"]]
    assert first["crop_x"] + first["crop_w"] < 370 and second["crop_x"] >= 360
    assert np.asarray(Image.open(tmp_path / first["crop_path"])).min() == 200
    assert np.asarray(Image.open(tmp_path / second["crop_path"])).max() <= 200
