"""Find cross-split document pairs with five-word Jaccard similarity of at least 0.80."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from numba import njit

from .data import examples


def shingles(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return set(zip(words, words[1:], words[2:], words[3:], words[4:], strict=False))


def signature(text):
    # Hash only after deduplication. Keeping collisions as repeated keys ensures
    # they can only add candidates. Check the original strings for every hit.
    items = shingles(text)
    keys = np.fromiter(map(hash, items), dtype=np.int64, count=len(items))
    keys.sort()
    return keys


@njit(cache=True)
def _candidate(left, right):
    # 5*intersection >= 4*union iff 9*intersection >= 4*(len(left)+len(right)).
    required = (4 * (len(left) + len(right)) + 8) // 9
    i = j = shared = 0
    while shared < required:
        if shared + min(len(left) - i, len(right) - j) < required:
            return False
        if left[i] < right[j]:
            i += 1
        elif left[i] > right[j]:
            j += 1
        else:
            shared += 1
            i += 1
            j += 1
    return True


@njit(cache=True)
def _cross_split(keys, offsets, widths, inverted, owners, roles):
    seen = np.full(len(roles), -1)
    pairs = []
    for i in range(len(roles)):
        left = keys[offsets[i] : offsets[i + 1]]
        for item in left[: widths[i]]:
            lo = np.searchsorted(inverted, item)
            hi = np.searchsorted(inverted, item, side="right")
            for j in owners[lo:hi]:
                if j >= i or roles[i] == roles[j] or seen[j] == i:
                    continue
                seen[j] = i
                right = keys[offsets[j] : offsets[j + 1]]
                if _candidate(left, right):
                    pairs.append((int(j), i))
    return pairs


def candidates(signatures, roles):
    """A pair above the cutoff shares at least ceil(0.8*n) keys of each set.

    In any shared ordering, the first matching key therefore falls within
    the first n - ceil(0.8*n) + 1 positions of both sets.
    """
    sizes = np.asarray([len(s) for s in signatures], dtype=np.int64)
    if not len(sizes):
        return []
    if not sizes.all():
        raise ValueError("The overlap check requires at least five words per document")
    widths = sizes - (4 * sizes + 4) // 5 + 1
    offsets = np.r_[0, sizes.cumsum()]
    prefixes = np.concatenate([s[:n] for s, n in zip(signatures, widths, strict=True)])
    owners = np.repeat(np.arange(len(sizes), dtype=np.int32), widths)
    order = prefixes.argsort()
    return _cross_split(
        np.concatenate(signatures),
        offsets,
        widths,
        prefixes[order],
        owners[order],
        np.asarray(roles),
    )


def compare(documents):
    """Index documents in one process so all keys use the same hash seed."""
    signatures, ids, roles, texts = [], [], [], []
    for role, key, text in documents:
        signatures.append(signature(text))
        ids.append(key)
        roles.append(role)
        texts.append(text)
    pairs = []
    for i, j in sorted(candidates(signatures, roles)):
        left, right = shingles(texts[i]), shingles(texts[j])
        shared = len(left & right)
        total = len(left) + len(right) - shared
        if 5 * shared >= 4 * total:
            pairs.append((ids[i], ids[j], shared / total))
    return len(ids), pairs


def check_near_duplicates(training, benchmark, cache):
    rows = (
        (role, row["document_id"], row["text"])
        for role, (root, split) in enumerate(
            [(training, "train"), (benchmark, "dev"), (benchmark, "test")]
        )
        if root is not None
        for row in examples(root, split, cache=cache)
    )
    count, pairs = compare(rows)
    if pairs:
        a, b, score = pairs[0]
        raise ValueError(
            f"Found {len(pairs)} cross-split near duplicates, including {a} and {b} "
            f"with Jaccard similarity {score:.6f}"
        )
    return {"documents": count, "words_per_shingle": 5, "minimum_jaccard": 0.8, "pairs": 0}
