"""Shared invariants for the released labels and new training examples."""

from __future__ import annotations

from .attribution import document_attribution


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_spans(row):
    """Require a continuous partition in Unicode code points, including whitespace."""
    counts = {"H": 0, "AA": 0, "AG": 0}
    pos = 0
    key = row["document_id"]
    for span in row["spans"]:
        a, b, label = span["start"], span["end"], span["label"]
        check(label in counts and pos == a and a < b, f"Invalid span in {key}")
        pos = b
        counts[label] += b - a
    check(pos == row["characters"] and pos > 0, f"Incomplete attribution for {key}")
    _, share, verdict = document_attribution(counts.values())
    check(
        share == row["ai_share"] and verdict == row["verdict"],
        f"Document attribution mismatch for {key}",
    )
    if row["origin"] == "original":
        check(counts["H"] == pos and len(row["spans"]) == 1, f"Unexpected original label in {key}")


def validate_witnesses(labels, witnesses, part_lengths):
    if len(labels) != len(witnesses):
        raise ValueError("Every clause needs a witness list")
    for label, ranges in zip(labels, witnesses, strict=True):
        if bool(ranges) != (label in ("H", "AA")):
            raise ValueError("Expected witnesses for H and AA only")
        for ref in ranges:
            part = ref["part"]
            if not (
                0 <= part < len(part_lengths)
                and 0 <= ref["start"] < ref["end"] <= part_lengths[part]
            ):
                raise ValueError("A witness falls outside its human evidence")
