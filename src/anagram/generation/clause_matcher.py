"""Classify target clauses against the visible human text, retaining source offsets."""

from functools import cached_property

import numpy as np

from .alignment import Alignment
from .matching import bounded_literal, ngrams, normalize, spans_of, target_precision, vectors


class ClauseMatcher:
    def __init__(self, encoder, policy):
        self.encoder = encoder
        self.policy = policy

    @cached_property
    def alignment(self):
        return Alignment()

    def units(self, source, targets):
        targets = list(dict.fromkeys(targets))
        if not source.texts:
            return dict.fromkeys(targets, ("AG", None))

        policy = self.policy
        width = policy["character_ngram_width"]
        postings = {}
        sizes = []
        for j, witness in enumerate(source.texts):
            grams = ngrams(normalize(witness), width)
            sizes.append(grams.total())
            for gram, count in grams.items():
                postings.setdefault(gram, []).append((j, count))
        sizes = np.asarray(sizes)
        result, pending = {}, {}
        for target in targets:
            chain = source.copied_clause(target)
            stripped = target.strip()
            quotes = {'"': '"', "'": "'", "“": "”", "‘": "’"}
            if (
                not chain
                and len(stripped) >= 2
                and quotes.get(stripped[0]) == stripped[-1]
                and len(stripped[1:-1].split()) >= policy["quoted_copy_min_words"]
            ):
                chain = source.copied_clause(stripped[1:-1].strip())
            if chain:
                result[target] = ("H", [item[1:] for item in chain])
                continue
            if stripped and len(stripped.split()) >= policy["bounded_copy_min_words"]:
                copied = next(
                    (j for j, s in enumerate(source.texts) if bounded_literal(stripped, s)), None
                )
                if copied is not None:
                    result[target] = ("H", source.witnesses[copied])
                    continue
            grams = ngrams(normalize(target), width)
            shared = np.zeros(len(sizes), dtype=np.float32)
            for gram, count in grams.items():
                for j, other in postings.get(gram, ()):
                    shared[j] += min(count, other)
            total = sizes + grams.total()
            dice = 2 * np.divide(shared, total, out=np.zeros_like(shared), where=total > 0)
            best = int(np.argmax(dice))
            if float(dice[best]) >= policy["human"]:
                result[target] = ("H", source.witnesses[best])
            elif float(dice[best]) >= policy["lexical_assisted"]:
                result[target] = ("AA", source.witnesses[best])
            else:
                pending[target] = best

        if pending:
            targets = list(pending)
            pooled = np.clip(self.encoder.encode(targets) @ source.vec.T, -1, 1)
            candidates = {}
            for target, cosine in zip(targets, pooled, strict=True):
                nearest = np.argsort(-cosine, kind="stable")[: policy["retrieval_depth"]]
                candidates[target] = sorted(set(nearest.tolist()) | {pending[target]})
            pairs = [(t, source.texts[j]) for t, ids in candidates.items() for j in ids]
            alignment = self.alignment.score(pairs)
            embeddings = vectors(self.encoder, {s for pair in pairs for s in pair})
            weight = np.float32(policy["superpal_weight"])
            for target, ids in candidates.items():
                scores = []
                for j in ids:
                    witness = source.texts[j]
                    precision = target_precision(embeddings[target], embeddings[witness])
                    scores.append(
                        weight * np.float32(alignment[target, witness])
                        + (1 - weight) * np.float32(precision)
                    )
                best = int(np.argmax(scores))
                result[target] = (
                    ("AA", source.witnesses[ids[best]])
                    if float(scores[best]) >= policy["semantic"]
                    else ("AG", None)
                )
        return result

    def spans(self, source, text, cuts):
        labels = self.units(source, (text[a:b] for a, b in cuts))
        return spans_of([(a, b, *labels[text[a:b]]) for a, b in cuts])
