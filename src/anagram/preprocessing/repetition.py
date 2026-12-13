"""Lightweight repetition measurement for prose applicability."""

import re


def word_count(text):
    return len(re.findall(r"\b\w+(?:['’]\w+)*\b", text, re.UNICODE))


def repetition_fraction(text):
    """One linear scan for repeated 5-token sequences, used by the light policy.

    Tokens are case-sensitive Unicode words or punctuation. Count non-overlapping
    repeated occurrences after their first copy, weighted by token characters,
    divided by the normalized string length (including whitespace). The result
    measures repetition concentration, not probability or semantic similarity.
    """
    tokens = re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text, re.UNICODE)
    seen, repeated_chars, i = set(), 0, 0
    while i <= len(tokens) - 5:
        gram = tuple(tokens[i : i + 5])
        if gram in seen:
            repeated_chars += sum(map(len, gram))
            i += 5
        else:
            seen.add(gram)
            i += 1
    return repeated_chars / max(1, len(text))
