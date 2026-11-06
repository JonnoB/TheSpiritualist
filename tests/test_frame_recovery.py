"""Run with: uv run --with pytest --with numpy --with scipy pytest tests/test_frame_recovery.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "pipeline"))
from frame_recovery import recover  # noqa: E402

H, W = 1000, 700
LEFT, RIGHT = (50, 330), (370, 650)


def box(x, y):
    """A mask filling the given x and y ranges."""
    mask = np.zeros((H, W), dtype=bool)
    mask[y[0] : y[1], x[0] : x[1]] = True
    return mask


def regions_in_order(masks, labels):
    return [unit.region for unit in recover(masks, labels).units]


def test_columns_read_left_then_right():
    masks = [box(RIGHT, (100, 300)), box(LEFT, (100, 300)), box(LEFT, (320, 600)), box(RIGHT, (320, 600))]
    assert regions_in_order(masks, ["text"] * 4) == [1, 2, 0, 3]


def test_top_matter_reads_first():
    masks = [box(LEFT, (100, 500)), box(RIGHT, (100, 500)), box((300, 400), (20, 60)), box((50, 150), (20, 60))]
    labels = ["text", "text", "header", "header"]
    layout = recover(masks, labels)
    assert [unit.region for unit in layout.units] == [3, 2, 0, 1]
    assert layout.n_top == 2


def test_masthead_line_on_a_header_row_stays_in_top_matter():
    masks = [box((50, 300), (20, 60)), box((320, 450), (30, 50)), box(LEFT, (100, 500)), box(RIGHT, (100, 500))]
    layout = recover(masks, ["header", "text", "text", "text"])
    assert [unit.region for unit in layout.units] == [0, 1, 2, 3]
    assert layout.n_top == 2


def test_column_opener_below_the_header_reads_in_its_column():
    masks = [box((50, 150), (20, 40)), box(LEFT, (60, 500)), box(RIGHT, (60, 80)), box(RIGHT, (85, 500))]
    layout = recover(masks, ["header", "text", "text", "text"])
    assert [unit.region for unit in layout.units] == [0, 1, 2, 3]
    assert layout.n_top == 1


def test_lines_under_a_page_top_headline_stay_below_it():
    masks = [box((50, 650), (20, 60)), box((50, 650), (80, 130)), box((200, 500), (140, 160)), box((50, 650), (170, 400))]
    layout = recover(masks, ["header", "headline", "text", "text"])
    assert [unit.region for unit in layout.units] == [0, 1, 2, 3]


def test_tall_text_touching_a_header_row_is_not_top_matter():
    masks = [box((50, 150), (20, 60)), box(LEFT, (100, 800)), box(RIGHT, (30, 800))]
    assert recover(masks, ["header", "text", "text"]).n_top == 1


def test_units_on_the_same_row_read_left_to_right():
    masks = [box((50, 650), (100, 400)), box((350, 650), (410, 440)), box((50, 340), (415, 445))]
    assert regions_in_order(masks, ["text"] * 3) == [0, 2, 1]


def test_each_of_four_columns_reads_down_with_its_rows_left_to_right():
    columns = [(30, 170), (190, 330), (350, 490), (510, 650)]
    masks, expected = [], []
    for left, right in columns:
        middle = (left + right) // 2
        masks += [
            box((left, right), (100, 300)),
            box((middle + 5, right), (310, 340)),  # right of the row starts higher
            box((left, middle - 5), (315, 345)),
            box((left, right), (355, 800)),
        ]
        first = len(masks) - 4
        expected += [first, first + 2, first + 1, first + 3]
    assert regions_in_order(masks, ["text"] * 16) == expected


def test_single_column_page_reads_down_with_its_rows_left_to_right():
    masks = [
        box((100, 600), (100, 300)),
        box((360, 600), (310, 340)),
        box((100, 340), (315, 345)),
        box((100, 600), (355, 800)),
    ]
    assert regions_in_order(masks, ["text"] * 4) == [0, 2, 1, 3]


def test_full_width_region_divides_the_columns():
    masks = [
        box(LEFT, (100, 300)),
        box(RIGHT, (100, 300)),
        box((50, 650), (320, 380)),
        box(LEFT, (400, 700)),
        box(RIGHT, (400, 700)),
    ]
    assert regions_in_order(masks, ["text"] * 5) == [0, 1, 2, 3, 4]


def test_touching_columns_still_split():
    masks = [box((50, 351), (100, 900)), box((349, 650), (100, 900))]
    masks += [box((50, 351), (910, 950)), box((349, 650), (910, 950))]
    assert regions_in_order(masks, ["text"] * 4) == [0, 2, 1, 3]


def test_tables_and_lists_are_never_split():
    joined = box(LEFT, (400, 450)) | box(RIGHT, (420, 470))
    masks = [box(LEFT, (100, 390)), box(RIGHT, (100, 410)), joined, box(LEFT, (460, 800)), box(RIGHT, (480, 800))]
    for label in ("table", "list"):
        labels = ["text", "text", label, "text", "text"]
        assert recover(masks, labels).split_regions() == []


def test_breaching_list_stays_whole_without_dividing_the_page():
    joined = box(LEFT, (400, 480)) | box(RIGHT, (420, 450))
    masks = [box(LEFT, (100, 390)), box(RIGHT, (100, 410)), joined, box(LEFT, (490, 800)), box(RIGHT, (460, 800))]
    labels = ["text", "text", "list", "text", "text"]
    assert regions_in_order(masks, labels) == [0, 2, 3, 1, 4]


def test_region_in_many_pieces_stays_whole():
    letters = box(LEFT, (400, 480))
    for x in range(380, 650, 50):
        letters = letters | box((x, x + 30), (420, 450))
    masks = [box(LEFT, (100, 390)), box(RIGHT, (100, 410)), letters, box(LEFT, (490, 800)), box(RIGHT, (460, 800))]
    layout = recover(masks, ["text"] * 5)
    assert layout.split_regions() == []
    assert [unit.region for unit in layout.units] == [0, 2, 3, 1, 4]


def test_region_breaching_a_gutter_is_split_into_pieces():
    joined = box(LEFT, (400, 450)) | box(RIGHT, (420, 470))
    masks = [box(LEFT, (100, 390)), box(RIGHT, (100, 410)), joined, box(LEFT, (460, 800)), box(RIGHT, (480, 800))]
    layout = recover(masks, ["text"] * 5)
    assert layout.split_regions() == [2]
    assert [unit.region for unit in layout.units] == [0, 2, 3, 1, 2, 4]


def test_confident_region_stays_whole():
    joined = box(LEFT, (400, 480)) | box(RIGHT, (420, 450))
    masks = [box(LEFT, (100, 390)), box(RIGHT, (100, 410)), joined, box(LEFT, (490, 800)), box(RIGHT, (460, 800))]
    labels = ["headline"] + ["text"] * 4
    assert recover(masks, labels, [0.9] * 5).split_regions() == []
    assert recover(masks, labels, [0.89] * 5).split_regions() == [2]


def test_split_keeps_pieces_in_the_same_column_together():
    joined = box((50, 180), (400, 450)) | box((200, 330), (400, 450)) | box(RIGHT, (420, 470))
    masks = [box(LEFT, (100, 390)), box(RIGHT, (100, 410)), joined, box(LEFT, (460, 800)), box(RIGHT, (480, 800))]
    layout = recover(masks, ["text"] * 5)
    assert [unit.region for unit in layout.units] == [0, 2, 3, 1, 2, 4]


def test_region_across_three_columns_is_cut_at_each_gutter():
    columns = [(50, 210), (240, 400), (430, 590)]
    joined = box(columns[0], (400, 440)) | box(columns[1], (400, 440)) | box(columns[2], (400, 440))
    masks = [box(c, (100, 390)) for c in columns] + [joined] + [box(c, (450, 800)) for c in columns]
    layout = recover(masks, ["text"] * 7)
    assert [unit.region for unit in layout.units] == [0, 3, 4, 1, 3, 5, 2, 3, 6]


def test_fragments_within_a_column_stay_whole():
    fragmented = box((50, 150), (400, 440)) | box((200, 330), (400, 440))
    masks = [box(LEFT, (100, 390)), fragmented, box(LEFT, (450, 800)), box(RIGHT, (100, 800))]
    layout = recover(masks, ["text"] * 4)
    assert layout.split_regions() == []
    assert [unit.region for unit in layout.units] == [0, 1, 2, 3]


def test_nested_columns_read_inside_their_block():
    masks = [
        box(LEFT, (100, 200)),
        box((50, 180), (220, 600)),
        box((200, 330), (220, 600)),
        box(LEFT, (620, 800)),
        box(RIGHT, (100, 800)),
    ]
    assert regions_in_order(masks, ["text"] * 5) == [0, 1, 2, 3, 4]


def test_breach_inside_a_nested_block_is_found():
    joined = box((50, 180), (300, 340)) | box((200, 330), (300, 340))
    masks = [
        box(LEFT, (100, 200)),
        box((50, 180), (220, 290)),
        box((200, 330), (220, 290)),
        joined,
        box((50, 180), (350, 600)),
        box((200, 330), (350, 600)),
        box(LEFT, (620, 800)),
        box(RIGHT, (100, 800)),
    ]
    layout = recover(masks, ["text"] * 8)
    assert layout.split_regions() == [3]
    assert [unit.region for unit in layout.units] == [0, 1, 3, 4, 2, 3, 5, 6, 7]


def test_region_ranks_use_the_largest_piece():
    joined = box(LEFT, (400, 410)) | box(RIGHT, (400, 500))
    masks = [box(LEFT, (100, 390)), box(RIGHT, (100, 390)), joined, box(LEFT, (420, 800)), box(RIGHT, (510, 800))]
    ranks = recover(masks, ["text"] * 5).region_ranks()
    assert list(np.argsort(ranks)) == [0, 3, 1, 2, 4]


def test_tree_indexes_units_in_reading_order():
    masks = [box(RIGHT, (100, 300)), box(LEFT, (100, 300)), box((50, 150), (20, 60))]
    layout = recover(masks, ["text", "text", "header"])
    assert layout.tree == [[1], [2]]
    assert [unit.region for unit in layout.units] == [2, 1, 0]
