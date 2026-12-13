"""Check the complete prefix join against brute force, including the exact threshold."""

import numpy as np
import pytest


@pytest.fixture
def overlap():
    pytest.importorskip("numba")
    from anagram import overlap

    return overlap


def test_prefix_join_matches_exhaustive_sets(overlap):
    rng = np.random.default_rng(23)
    population = [np.arange(60), np.arange(48), np.arange(47), np.arange(12, 60)]
    for _ in range(80):
        population.append(np.sort(rng.choice(70, size=rng.integers(34, 69), replace=False)))
    roles = np.arange(len(population)) % 3
    expected = {
        (i, j)
        for j, b in enumerate(population)
        for i, a in enumerate(population[:j])
        if roles[i] != roles[j] and 5 * len(set(a) & set(b)) >= 4 * len(set(a) | set(b))
    }
    assert set(overlap.candidates(population, roles)) == expected
    assert (0, 1) in expected and (0, 2) not in expected


def test_overlap_rechecks_full_strings_and_ignores_same_split(overlap, monkeypatch):
    corpus = [
        (0, "a", "First SECOND third fourth fifth sixth seventh eighth ninth"),
        (0, "b", "First second third fourth fifth sixth seventh eighth"),
        (1, "c", "Ｆirst second, third fourth fifth sixth seventh eighth!"),
        (2, "d", "one two three four five six seven eight"),
    ]
    assert overlap.compare(corpus) == (4, [("a", "c", 0.8), ("b", "c", 1.0)])
    monkeypatch.setattr(overlap, "hash", lambda _: 42, raising=False)
    assert overlap.compare(corpus) == (4, [("a", "c", 0.8), ("b", "c", 1.0)])
    with pytest.raises(ValueError, match="five words"):
        overlap.compare([(0, "short", "a short example")])
