"""Character-weighted document attribution and sentence localization metrics."""

import re

import numpy as np

from .preprocessing.integration import original_coordinates

LABELS = ("H", "AA", "AG")

_SENTENCE_END = re.compile("[.!?\u2026]+[\\\"'\u201d\u2019)\\]]*(?=\\s|$)|\\n\\s*\\n")


def document_attribution(counts):
    """Return weighted human fraction, weighted AI fraction and verdict for H/AA/AG counts."""
    human, assisted, generated = map(int, counts)
    if min(human, assisted, generated) < 0:
        raise ValueError("Character counts must be nonnegative")
    total = human + assisted + generated
    if not total:
        return None, None, None
    weighted_twice = assisted + 2 * generated
    verdict = (
        "Human"
        if 5 * weighted_twice <= total
        else "AI"
        if 5 * weighted_twice >= 8 * total
        else "Mixed"
    )
    return (2 * human + assisted) / (2 * total), weighted_twice / (2 * total), verdict


def project_gold(text, source_map, original, spans):
    """Only score mapped characters with unambiguous source annotations."""
    ends = np.array([s["end"] for s in spans], dtype=np.int32)
    labels = np.array([LABELS.index(s["label"]) for s in spans], dtype=np.int16)
    n = len(text)
    if original_coordinates({"text": text, "source_map": source_map}, original):
        return labels[np.searchsorted(ends, np.arange(n), side="right")]
    raw = np.full(n, -1, dtype=np.int32)
    for segment in source_map:
        a, b, lo, hi = (segment[k] for k in ("start", "end", "source_start", "source_end"))
        if lo is None:
            continue
        if segment["kind"] == "linear":
            raw[a:b] = np.arange(lo, hi)
        elif lo < hi and np.searchsorted(ends, lo, side="right") == np.searchsorted(
            ends, hi - 1, side="right"
        ):
            raw[a:b] = lo
    return np.where(raw >= 0, labels[np.searchsorted(ends, raw, side="right")], -100)


def sentence_votes(text, eligible, *label_arrays):
    """Return sentence ends, eligible character counts and one vote per label array.

    A vote of 3 means no class covers more than half of a sentence's eligible characters.
    """

    if len(text) != len(eligible) or any(len(labels) != len(text) for labels in label_arrays):
        raise ValueError("Character labels must align with the evaluated text")
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    if not ends or ends[-1] != len(text):
        ends.append(len(text))
    indices = np.flatnonzero(eligible)
    owners = np.searchsorted(ends, indices, side="right")
    size = np.bincount(owners, minlength=len(ends))
    votes = []
    for labels in label_arrays:
        sample = labels[indices]
        if np.any((sample < 0) | (sample > 2)):
            raise ValueError("Missing or invalid attribution on a scored character")
        counts = np.bincount(3 * owners + sample, minlength=3 * len(ends)).reshape(-1, 3)
        votes.append(np.where(2 * counts.max(axis=1) > size, counts.argmax(axis=1), 3))
    return ends, size, votes


def sentence_confusion(text, reference, prediction, nonspace):
    """Vote on identical labeled characters. Column 3 represents no predicted majority."""
    if len(nonspace) != len(reference):
        raise ValueError("Character labels must align with the evaluated text")
    _, size, (gold, called) = sentence_votes(
        text, nonspace & (reference >= 0), reference, prediction
    )
    keep = gold != 3
    matrix = np.bincount(4 * gold[keep] + called[keep], minlength=12).reshape(3, 4)
    return matrix, int(np.sum((size > 0) & ~keep))
