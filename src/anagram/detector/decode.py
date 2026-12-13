"""Viterbi decoding and sentence voting for the three authorship states."""

import numpy as np
from numba import njit

from ..attribution import _SENTENCE_END


@njit(cache=True)
def path(unary, transition):
    n = len(unary)
    result = np.empty(n, dtype=np.int8)
    if n == 0:
        return result
    scores = unary[0].copy()
    back = np.empty((n, 3), dtype=np.int8)
    for i in range(1, n):
        after = np.empty(3, dtype=np.float64)
        for new in range(3):
            best = scores[new]
            previous = new
            for old in range(3):
                score = scores[old] + transition[i - 1]
                if old != new and score > best:
                    best = score
                    previous = old
            back[i, new] = previous
            after[new] = best + unary[i, new]
        scores = after
    label = np.argmax(scores)
    for i in range(n - 1, -1, -1):
        result[i] = label
        if i:
            label = back[i, label]
    return result


def viterbi(unary, mixed, lam, gam):
    transition = np.minimum(0.0, -lam + gam * (0.5 * (mixed[:-1] + mixed[1:]))).astype(np.float64)
    return path(unary.astype(np.float64, copy=False), transition)


@njit(cache=True)
def sentence_vote(labels, sentence):
    result = labels.copy()
    start = 0
    while start < len(labels):
        counts = np.zeros(3, dtype=np.int64)
        stop = start
        while stop < len(labels) and sentence[stop] == sentence[start]:
            counts[labels[stop]] += 1
            stop += 1
        result[start:stop] = np.argmax(counts)
        start = stop
    return result


_BUCKETS = np.arange(15) / 14  # the segment head's buckets, as AI fractions from 0 to 1
_PHI = np.stack(
    [
        np.maximum(0, 1 - 2 * _BUCKETS),
        np.maximum(0, 1 - 2 * np.abs(_BUCKETS - 0.5)),
        np.maximum(0, 2 * _BUCKETS - 1),
    ]
)  # each bucket's weight on human / AI-assisted / AI-generated


def _windows(n, window, stride):
    if n <= 0:
        return []
    if n <= window:
        return [(0, n)]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] != n - window:
        starts.append(n - window)
    return [(s, s + window) for s in starts]


def _unary(x, crf):
    return x @ np.asarray(crf["W"]).T + np.asarray(crf["alpha"]) + np.asarray(crf["delta"])


def _sentence_ids(text, offsets):
    """Index of the sentence each token belongs to (by the token's middle character)."""
    ends = np.asarray([m.end() for m in _SENTENCE_END.finditer(text)], np.int64)
    middle = (offsets[:, 0] + np.maximum(offsets[:, 1] - 1, offsets[:, 0])) // 2
    return np.searchsorted(ends, middle, side="right")


def _merge_short(labels, l_min):
    """Merge runs shorter than l_min tokens into a neighbour (the longer one when the two neighbours differ)."""
    if l_min <= 1 or not len(labels):
        return labels
    cut = np.flatnonzero(np.diff(labels)) + 1
    runs = [
        [int(labels[a]), int(b - a)]
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(labels)], strict=True)
    ]
    while len(runs) > 1:
        i = next((k for k, (_, n) in enumerate(runs) if n < l_min), None)
        if i is None:
            break
        if i == 0 or i == len(runs) - 1:
            j = 1 if i == 0 else i - 1
        elif runs[i - 1][0] == runs[i + 1][0]:
            j = i - 1
        else:
            j = i - 1 if runs[i - 1][1] >= runs[i + 1][1] else i + 1
        runs[j][1] += runs[i][1]
        del runs[i]
        k = 0
        while k < len(runs) - 1:
            if runs[k][0] == runs[k + 1][0]:
                runs[k][1] += runs[k + 1][1]
                del runs[k + 1]
            else:
                k += 1
    return np.repeat([r[0] for r in runs], [r[1] for r in runs]).astype(np.int8)


def decode(features, text, offsets, crf):
    x, mixed = features
    states = viterbi(_unary(x, crf), mixed, crf["lambda"], crf["gamma"])
    return _merge_short(sentence_vote(states, _sentence_ids(text, offsets)), crf["l_min"])
