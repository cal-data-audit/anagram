"""Fit token emission scores, sequence smoothing and the human prior on dev."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..detector.decode import _merge_short, _sentence_ids, _unary, sentence_vote, viterbi
from .common import macro_f1, token_confusion
from .targets import IGNORE


def emissions(view, passages, seed):
    features = [
        pair
        for start in range(0, len(passages), 64)
        for pair in view.features_many([p.ids for p in passages[start : start + 64]])
    ]
    labels = np.concatenate([p.labels for p in passages])
    indices = np.flatnonzero(labels != IGNORE)
    if len(indices) > 400_000:
        indices = np.random.default_rng(seed).choice(indices, 400_000, replace=False)
    if len(np.unique(labels[indices])) != 3:
        raise ValueError("Calibration requires supervised tokens from all three classes")
    x = np.concatenate([unary for unary, _ in features])[indices]
    fit = LogisticRegression(C=1.0, max_iter=400, solver="lbfgs").fit(
        x.astype(np.float64), labels[indices]
    )
    params = {"W": fit.coef_.tolist(), "alpha": fit.intercept_.tolist(), "delta": [0.0, 0.0, 0.0]}
    observations = [
        (_unary(x, params), mixed, _sentence_ids(p.text, p.offsets))
        for p, (x, mixed) in zip(passages, features, strict=True)
    ]
    return params, observations, len(indices)


def voted(observation, strength, dependence, delta=0.0):
    unary, mixed, owners = observation
    if delta:
        unary = unary + np.asarray([delta, 0.0, 0.0])
    return sentence_vote(viterbi(unary, mixed, strength, dependence), owners)


def smoothing(passages, observations):
    best = -1.0
    parameters = None
    minimums = (1, 8, 16)
    for strength in (0.0, 0.5, 2.0, 8.0, 16.0, 32.0):
        for dependence in (0.0, 1.0, 2.0):
            groups = {k: defaultdict(lambda: np.zeros((3, 3), np.int64)) for k in minimums}
            for p, obs in zip(passages, observations, strict=True):
                states = voted(obs, strength, dependence)
                stratum = p.stratum
                for minimum in minimums:
                    groups[minimum][stratum] += token_confusion(
                        p.labels, _merge_short(states, minimum)
                    )
            for minimum, data in groups.items():
                score = float(np.mean([macro_f1(cm) for cm in data.values()]))
                if score > best:
                    best = score
                    parameters = {"lambda": strength, "gamma": dependence, "l_min": minimum}
    return parameters, best


def adjust_prior(passages, observations, crf, target):
    """Choose the smallest human shift that meets the development budget if feasible."""
    controls = []
    for p, obs in zip(passages, observations, strict=True):
        if p.original:
            owners = np.searchsorted(p.offsets[:, 0], np.arange(len(p.text)), side="right") - 1
            weights = np.bincount(np.clip(owners, 0, len(p.ids) - 1), minlength=len(p.ids))
            controls.append((p.document_id, obs, weights))
    if not controls:
        raise ValueError("No original human calibration passages")
    results = []
    for delta in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        counts = defaultdict(lambda: np.zeros(3, dtype=float))
        for document_id, obs, weights in controls:
            states = voted(obs, crf["lambda"], crf["gamma"], delta)
            counts[document_id] += np.bincount(
                _merge_short(states, crf["l_min"]), weights=weights, minlength=3
            )
        # This training constraint uses the unweighted H share. The benchmark
        # applies its own weighted three-way verdict and binary cutoff.
        flagged = int(sum(c[0] < 0.90 * c.sum() for c in counts.values()))
        results.append(
            {
                "delta_h": delta,
                "human_documents": len(counts),
                "flags": flagged,
                "fpr": flagged / len(counts),
            }
        )
        if results[-1]["fpr"] <= target:
            break
    return min(results, key=lambda row: (max(0, row["fpr"] - target), row["delta_h"]))


def fit_decoder(view, passages, seed, target):
    coefficients, observations, n = emissions(view, passages, seed)
    params, score = smoothing(passages, observations)
    chosen = adjust_prior(passages, observations, params, target)
    crf = {**coefficients, **params, "delta": [chosen["delta_h"], 0.0, 0.0]}
    return crf, {"fitted_tokens": n, "mean_stratum_token_f1": score, "human_prior": chosen}
