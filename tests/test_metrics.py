import math

import numpy as np
import pytest

from anagram.attribution import document_attribution, sentence_confusion
from anagram.data import write_parquet
from anagram.evaluation.metrics import (
    auroc,
    classification,
    confusion,
    cutoff,
    fit_upper,
    labels,
    three_way,
)
from anagram.evaluation.report import Panel, binary, check_sentence_support, read_predictions


@pytest.mark.parametrize(
    ("counts", "share", "label"),
    [
        ((9, 0, 1), 0.1, "Human"),
        ((8, 2, 0), 0.1, "Human"),
        ((7, 3, 0), 0.15, "Mixed"),
        ((0, 10, 0), 0.5, "Mixed"),
        ((2, 0, 8), 0.8, "AI"),
        ((0, 4, 6), 0.8, "AI"),
        ((0, 0, 0), None, None),
    ],
)
def test_attribution_thresholds(counts, share, label):
    human, ai, verdict = document_attribution(counts)
    assert (ai, verdict) == (share, label)
    if share is not None:
        assert human + ai == pytest.approx(1.0)


def test_unknown_values_and_negative_counts_are_errors():
    with pytest.raises(ValueError):
        document_attribution((-1, 2, 3))
    with pytest.raises(ValueError):
        labels(["Human", "abstain"])


def test_sentence_abstention_and_mask():
    text = "Ab. Cd. EF"
    # First prediction ties on two scorable characters, second is an AA majority.
    gold = np.array([0, 0, -1, -1, 1, 1, 1, -1, 0, 2])
    pred = np.array([0, 2, 2, 0, 1, 1, 0, 1, 1, 1])
    counts, omitted = sentence_confusion(
        text, gold, pred, np.array([not c.isspace() for c in text])
    )
    assert omitted == 1
    assert counts.tolist() == [[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0]]
    report = classification(counts)
    assert report["accuracy"] == 0.5
    assert report["macro_f1"] == pytest.approx(1 / 3)
    assert report["recall"] == [0.0, 1.0, None]


def test_endpoint_auroc_and_ties():
    assert auroc([1, 2], [2, 3]) == 0.875
    assert auroc([1, 1], [1, 1]) == 0.5
    assert auroc([], [1]) is None


@pytest.mark.parametrize("budget", [0, 0.0001, 0.01, 0.1999, 0.2, 0.5, 0.999])
def test_cutoff_keeps_ties_and_maximizes_flags(budget):
    a = np.array([3, 9, 6, 7, 6, 4, 4, 9, 2, 1])
    c = cutoff(a, budget)
    rate = (a > c).sum()
    assert rate <= math.floor(len(a) * budget)
    assert (a >= c).sum() > math.floor(len(a) * budget)


@pytest.mark.parametrize(
    ("scores", "cap"), [([], 0.1), ([1], 1), ([1], -0.1), ([np.nan], 0.5), ([np.inf], 0)]
)
def test_cutoff_rejects_bad_inputs(scores, cap):
    with pytest.raises(ValueError):
        cutoff(scores, cap)


def test_upper_cutoff_agrees_with_exhaustive_tie_groups():
    rng = np.random.default_rng(721)
    for lower in (-1, 0, 2, 4):
        for _ in range(12):
            scores = rng.integers(0, 5, 30)
            gold = rng.integers(0, 3, 30)

            def f1(upper, scores=scores, gold=gold, lower=lower):
                return classification(confusion(gold, three_way(scores, lower, upper)))["macro_f1"]

            candidates = sorted({lower, *scores[scores > lower]})
            assert fit_upper(scores, gold, lower) == max(candidates, key=f1)


@pytest.fixture
def panel():
    return Panel(
        ["x", "y", "z"],
        np.array([0, 0, 2]),
        np.array([True, False, False]),
        np.zeros(3, bool),
        np.array(["human_control", "a", "a"]),
        np.array(["", "g", "h"]),
    )


def test_original_false_positives_exclude_human_labeled_outputs(panel):
    counts = binary(panel, np.array([False, True, True]))
    assert counts["original_fpr"] == {"flagged": 0, "count": 1, "rate": 0.0}
    assert counts["ai_recall"]["count"] == 1
    assert counts["mixed_flagged"]["rate"] is None


def test_align_predictions_by_id(tmp_path, panel):
    path = tmp_path / "scores.parquet"
    data = [
        {"document_id": k, "score": float(i), "verdict": "Human"} for i, k in enumerate(panel.ids)
    ]
    write_parquet(path, data[::-1])
    scores, _, matrix = read_predictions(path, panel)
    assert scores.tolist() == [0, 1, 2] and matrix is None
    write_parquet(path, data[:1])
    original, writers = read_predictions(path, panel, calibration=True)
    assert original.tolist() == [0] and writers is None
    for bad in [
        data[1:],
        data + [data[0]],
        data + [dict(data[0], document_id="new")],
        [dict(data[0], score=np.nan), *data[1:]],
        [dict(data[0], verdict="unknown"), *data[1:]],
        [dict(r, sentence_confusion=[0] * 11) for r in data],
    ]:
        write_parquet(path, bad)
        with pytest.raises(ValueError):
            read_predictions(path, panel)


def test_sentence_support_is_checked_by_document_and_label(panel):
    reference = np.zeros((3, 3), dtype=np.int64)
    reference[1, 0] = reference[2, 2] = 3
    # Full abstention retains the denominator.
    counts = np.zeros((3, 3, 4), dtype=np.int64)
    counts[:, :, 3] = reference
    check_sentence_support(panel, counts, reference)
    with pytest.raises(ValueError, match="Sentence support differs"):
        check_sentence_support(panel, counts[[0, 2, 1]], reference)
    counts[1, 0, 3] -= 1
    with pytest.raises(ValueError, match="including y"):
        check_sentence_support(panel, counts, reference)


@pytest.mark.parametrize("score", [None, True, "1.5"])
def test_scores_are_numeric(panel, score, tmp_path):
    path = tmp_path / "calibration.parquet"
    write_parquet(path, [dict(document_id="x", score=score)])
    with pytest.raises(ValueError, match="numeric"):
        read_predictions(path, panel, calibration=True)
