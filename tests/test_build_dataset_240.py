import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts" / "pipeline"))
import pandas as pd
from build_dataset_240 import gpu_hours, read_file


def record(custom_id, texts):
    choices = [
        {"index": i, "message": {"content": t}, "finish_reason": "length" if i == 1 else "stop"}
        for i, t in enumerate(texts)
    ]
    usage = {"prompt_tokens": 100, "completion_tokens": 50}
    return {"custom_id": custom_id, "response": {"status_code": 200, "body": {"choices": choices, "usage": usage, "created": 1000}}}


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_single_choice_keeps_its_id(tmp_path):
    rows, failed = read_file(write(tmp_path / "a.jsonl", [record("p_001", ["hello"])]))
    assert failed == 0
    assert rows == [{"custom_id": "p_001", "text": "hello", "capped": False, "prompt_tokens": 100, "completion_tokens": 50, "created": 1000}]


def test_each_choice_becomes_a_sample_and_tokens_are_split(tmp_path):
    rows, _ = read_file(write(tmp_path / "a.jsonl", [record("p_001", list("abcde"))]))
    assert [r["custom_id"] for r in rows] == [f"p_001__s0{i}" for i in range(5)]
    assert [r["text"] for r in rows] == list("abcde")
    assert [r["capped"] for r in rows] == [False, True, False, False, False]
    assert sum(r["prompt_tokens"] for r in rows) == 100
    assert sum(r["completion_tokens"] for r in rows) == 50


def test_gpu_hours_leaves_out_long_pauses():
    assert gpu_hours(pd.Series([200, 0, 100, 9000, 9100])) == round(300 / 3600, 3)


from build_dataset_240 import clean_text


def test_model_remarks_are_removed():
    for remark in [
        "There are no visible text or mathematical content on this page.",
        "The text is extremely faint and mostly illegible, with only a few scattered letters partially visible.",
        "The text on the page is extremely faint and mostly illegible. Here is what can be reliably transcribed:\n\n\"1988\nswimming\"",
        "Apologies, but the image is upside down and mostly illegible.",
        "[The page is blank. There is no text or content to transcribe.]",
        "There was no text or content on the provided page to transcribe as natural English.",
    ]:
        assert clean_text(remark) == ("", remark, 0)


def test_victorian_prose_is_kept():
    for prose in [
        "I am sorry to say that these \"sittings\" used to exhaust him so much that he gave them up.",
        "There is no death. The stars go down\nTo rise upon some fairer shore;",
        "The translator is careful to transcribe these last few lines, in order to show the friendly feeling.",
        "I cannot understand the affirmation that the physical body is evolved from lower types.",
        "Here is an experiment with a fragment of volcanic matter:—",
    ]:
        assert clean_text(prose) == (prose, None, 0)


def test_figure_placeholders_are_stripped():
    assert clean_text("A Hymn.\n\n![A decorative wave-like line](page_0_0_100_10.png)") == ("A Hymn.", None, 1)
    assert clean_text(None) == ("", None, 0)
