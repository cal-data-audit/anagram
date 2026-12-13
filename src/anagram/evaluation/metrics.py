"""Document decisions, grouped ties and three-state fractions."""

from __future__ import annotations

import math

import numpy as np

CLASSES = ("Human", "Mixed", "AI")


def labels(values):
    """Encode the documented order. Other verdicts are errors, including nulls."""
    lookup = {s: i for i, s in enumerate(CLASSES)}
    try:
        return np.fromiter((lookup[v] for v in values), dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Unknown document verdict {exc}") from exc


def cutoff(negative, cap):
    """Flag strictly above this score. A tie never splits across decisions."""
    negative = np.sort(np.asarray(negative, dtype=np.float64))
    if (
        not 0 <= cap < 1
        or negative.ndim != 1
        or not len(negative)
        or not np.isfinite(negative).all()
    ):
        raise ValueError("Expected finite calibration scores and a budget in [0, 1)")
    return float(negative[-1 - math.floor(cap * len(negative))])


def auroc(negative, positive):
    """Pairwise concordance with half credit for ties."""
    if not len(negative) or not len(positive):
        return None
    ordered = np.sort(negative)
    left = np.searchsorted(ordered, positive, side="left")
    right = np.searchsorted(ordered, positive, side="right")
    return float((left + right).mean() / (2 * len(ordered)))


def confusion(gold, called):
    return np.bincount(3 * gold + called, minlength=9).reshape(3, 3)


def per_class_f1(counts):
    """Rows are gold, columns are predictions. The optional last column is abstention."""
    den = counts.sum(-1) + counts.sum(-2)[..., :3]
    return np.divide(
        2 * counts.diagonal(axis1=-2, axis2=-1),
        den,
        out=np.zeros_like(den, dtype=float),
        where=den > 0,
    )


def classification(counts):
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape not in ((3, 3), (3, 4)) or np.any(counts < 0):
        raise ValueError("Expected a nonnegative 3x3 or 3x4 confusion matrix")
    support = counts.sum(1)
    total = int(support.sum())
    return {
        "count": total,
        "support": support.tolist(),
        "confusion": counts.tolist(),
        "accuracy": float(counts.trace() / total) if total else None,
        "macro_f1": float(per_class_f1(counts).mean()) if total else None,
        "recall": [
            float(k / n) if n else None for k, n in zip(counts.diagonal(), support, strict=True)
        ],
    }


def fit_upper(scores, gold, lower):
    """Maximize calibration-output macro-F1. Resolve ties to the smallest upper cutoff."""
    positive = scores > lower
    matrix = confusion(gold, positive.astype(np.int64) * 2)
    unique, inverse = np.unique(scores[positive], return_inverse=True)
    moves = np.bincount(3 * inverse + gold[positive], minlength=3 * len(unique)).reshape(-1, 3)
    matrices = np.repeat(matrix[None, :, :], len(unique) + 1, axis=0)
    matrices[1:, :, 1] += moves.cumsum(0)
    matrices[1:, :, 2] -= moves.cumsum(0)
    best = per_class_f1(matrices).mean(-1).argmax()
    return float(np.r_[lower, unique][best])


def three_way(scores, lower, upper):
    return np.select([scores <= lower, scores <= upper], [0, 1], default=2)


def flag_rate(flags, mask):
    n = int(mask.sum())
    k = int(flags[mask].sum())
    return {"flagged": k, "count": n, "rate": k / n if n else None}
