"""Label rendered writing using clause boundaries and visible human evidence."""

from __future__ import annotations

import json
from pathlib import Path

from ..sources.render import document_text
from .boundaries import split_text

POLICY = json.loads(Path(__file__).with_name("policy.json").read_text())


def intervals(ends, size):
    begins = [0, *ends[:-1]]
    if (
        not ends
        or any(type(v) is not int for v in ends)
        or ends[-1] != size
        or any(a >= b for a, b in zip(begins, ends, strict=True))
    ):
        raise ValueError("Clause ends must partition the entire rendered field")
    return list(zip(begins, ends, strict=True))


def evidence_parts(request):
    return [document_text("rendered_prose", piece) for piece in request["evidence"]]


def human_sources(request, router=None, reviewers=None):
    sources = []
    parts = evidence_parts(request)
    supplied = request.get("evidence_ends", {})
    required = {str(i) for i, text in enumerate(parts) if text}
    if router is None and (not isinstance(supplied, dict) or supplied.keys() != required):
        raise ValueError("Supply evidence_ends for each part listed in unsegmented_evidence")
    for i, text in enumerate(parts):
        if not text:
            continue
        if router is not None:
            cuts = split_text(router, text, models=reviewers)
        else:
            ends = supplied[str(i)]
            if not isinstance(ends, list):
                raise ValueError("Expected a list of exclusive clause ends for each evidence part")
            cuts = intervals(ends, len(text))
        if not cuts:
            raise ValueError("Could not segment a source field")
        sources.append((i, text, cuts))
    return sources


class Labeler:
    """Use supplied clause offsets or request boundaries for new text."""

    def __init__(self):
        self.matcher = None

    def label(self, request, text, ends=None, *, router=None, reviewers=None):
        if not text:
            raise ValueError("Labeling requires a nonempty passage")
        if ends is None:
            if router is None:
                raise ValueError("Supply clause ends or a reviewer")
            cuts = split_text(router, text, models=reviewers)
            if not cuts:
                raise ValueError("Could not segment the generated passage")
        else:
            cuts = intervals(ends, len(text))
        inputs = human_sources(request, router, reviewers)
        exact = next((i for i, t, _ in inputs if text == t), None)
        if exact is not None or not inputs:
            return [
                dict(
                    start=a,
                    end=b,
                    label="AG" if exact is None else "H",
                    human_witnesses=[] if exact is None else [dict(part=exact, start=a, end=b)],
                )
                for a, b in cuts
            ]
        if self.matcher is None:
            from .clause_matcher import ClauseMatcher
            from .matching import Embeddings

            self.matcher = ClauseMatcher(Embeddings(), POLICY)
        from .matching import Sources

        source = Sources(inputs, self.matcher.encoder)
        result = self.matcher.spans(source, text, cuts)
        if len(self.matcher.encoder.cache) > 50_000:
            self.matcher.encoder.cache.clear()
        return result
