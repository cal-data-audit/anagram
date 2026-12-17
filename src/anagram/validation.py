"""Shared invariants for the released labels and new training examples."""

from __future__ import annotations

import hashlib
import json

from .attribution import document_attribution


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_body(row):
    text = row["text"]
    check(
        isinstance(text, str)
        and len(text) == row["characters"] > 0
        and digest(text) == row["sha256"],
        f"Document checksum mismatch for {row['document_id']}",
    )
    return text


def request_digest(row):
    parts = [row[k] for k in ("stages", "prefix", "suffix", "evidence", "mirror")]
    return digest(json.dumps(parts, ensure_ascii=False, separators=(",", ":")))


def validate_request(row):
    key = row["request_id"]
    check(request_digest(row) == row["sha256"], f"Request checksum mismatch for {key}")
    check(row["stages"], f"Missing stages for {key}")
    for i, stage in enumerate(row["stages"]):
        check(
            isinstance(stage, str)
            and stage.strip()
            and stage.count("[[anagram:parent]]") == int(i > 0),
            f"Invalid stage or parent reference for {key}",
        )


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
