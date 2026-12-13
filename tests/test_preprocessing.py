from pathlib import Path

import pytest

from anagram.preprocessing import Policy, Preprocessor, project_span
from anagram.preprocessing.integration import (
    original_coordinates,
    prepare_record,
    remap_annotations,
)

PROSE = (Path(__file__).parents[1] / "examples/input.txt").read_text().strip()


def test_plain_text_roundtrip_and_nonapplicable():
    p = Preprocessor()
    r = p(PROSE)
    assert r["status"] == "ready" and r["coverage"]["retained_fraction"] == 1.0
    assert original_coordinates(r["model_inputs"][0], PROSE)
    small = p("A short note.")
    assert small["status"] == "not_applicable" and not small["model_inputs"]


def test_markdown_syntax_is_outside_source_ranges():
    raw = PROSE.replace("Grandma", "**Grandma**")
    start = raw.index("Grandma")
    spans = [dict(start=start, end=start + 7, label="AA")]
    r = prepare_record({"text": raw, "annotations": spans}, Preprocessor())
    part = r["model_inputs"][0]
    assert part["text"] == PROSE
    assert r["coverage"]["excluded"] == 4
    a = PROSE.index("Grandma")
    assert project_span(part["source_map"], a, a + 7) == [[start, start + 7]]
    assert r["label_summary"]["counts"] == {"AA": 7}
    assert r["model_inputs"] == Preprocessor()(raw)["model_inputs"]


def test_collapsed_character_with_ambiguous_annotation_is_masked():
    data = {
        "original_text": "e\u0301",
        "model_inputs": [
            {
                "input_id": 0,
                "text": "é",
                "source_map": [
                    dict(kind="normalized", start=0, end=1, source_start=0, source_end=2)
                ],
            }
        ],
    }
    spans = [dict(start=0, end=1, label="H"), dict(start=1, end=2, label="AG")]
    mapped = remap_annotations(data, spans)[0]
    assert mapped["spans"][0]["label"] is None
    assert mapped["unlabeled_nonspace_chars"] == 1
    with pytest.raises(ValueError, match="Overlapping"):
        remap_annotations(data, [spans[0], spans[0]])


def test_duplicate_block_is_counted_once():
    r = Preprocessor()(PROSE + "\n\n" + PROSE)
    assert r["status"] == "adjusted"
    assert r["coverage"]["retained_fraction"] == 0.5
    assert len(r["model_inputs"]) == 1 and r["model_inputs"][0]["text"] == PROSE


def test_rejection_after_passage_selection_drops_all_inputs():
    r = Preprocessor(Policy(max_document_repetition=0.05))(PROSE + " " + PROSE)
    assert r["status"] == "not_applicable"
    assert r["model_inputs"] == []
    assert r["coverage"]["retained"] == 0


def test_bad_policy_is_rejected():
    with pytest.raises(ValueError):
        Policy(min_words=0)
    with pytest.raises(ValueError):
        Policy(max_document_repetition=1.05)
