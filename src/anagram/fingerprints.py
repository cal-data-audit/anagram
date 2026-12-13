"""Compute duplicate checks locally, without publishing indexes of the text."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import batched

from .preprocessing import Preprocessor
from .preprocessing.trace import PROSE_TYPOGRAPHY
from .sources.readers import digest


def normalized(text):
    return digest(" ".join(text.lower().split()))


def comparison(text):
    """Match the crop selector's case, whitespace and typography normalization."""
    return digest(" ".join(text.translate(PROSE_TYPOGRAPHY).casefold().split()))


def identity_keys(text):
    """Check both complete documents and each model input after cleaning."""
    passages = [p["text"] for p in Preprocessor()(text)["model_inputs"]]
    if not passages:
        raise ValueError("Preprocessing declined a document")
    return {
        ("normalized", normalized(text)),
        ("comparison", comparison(text)),
        ("prepared", digest("\n\n".join(passages))),
        *(("passage", normalized(p)) for p in passages),
    }


def workers_for_checks(workers):
    if workers == 1:
        return nullcontext()
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def identities(texts, pool):
    """Bound queued text while scanning long splits."""
    for batch in batched(texts, 2048):
        groups = pool.map(identity_keys, batch, chunksize=32) if pool else map(identity_keys, batch)
        for group in groups:
            yield from group
