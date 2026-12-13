"""Score prose and map token decisions to retained text and original offsets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..attribution import LABELS, document_attribution, project_gold, sentence_confusion
from ..preprocessing import Preprocessor, project_span
from .decode import decode
from .language import document_language


@dataclass
class Input:
    text: str
    ids: np.ndarray
    offsets: np.ndarray
    source_map: list[dict]


def tokenize(text, tokenizer, processor):
    prepared = processor(text)
    parts = []
    for passage in prepared["model_inputs"]:
        enc = tokenizer(
            passage["text"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
            verbose=False,
        )
        if enc["input_ids"]:
            parts.append(
                Input(
                    passage["text"],
                    np.asarray(enc["input_ids"], dtype=np.int64),
                    np.array(enc["offset_mapping"], dtype=np.int32).reshape(-1, 2),
                    passage["source_map"],
                )
            )
    return prepared, parts


def decisions(part, features, crf):
    pred = decode(features, part.text, part.offsets, crf)
    # Attach whitespace between tokens to the preceding token.
    owner = np.searchsorted(part.offsets[:, 0], np.arange(len(part.text)), side="right") - 1
    return pred[np.clip(owner, 0, len(pred) - 1)]


def regions(part, labels):
    changes = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)].tolist()
    return [
        {
            "start": a,
            "end": b,
            "label": LABELS[labels[a]],
            "source_ranges": project_span(part.source_map, a, b),
        }
        for a, b in zip(changes, changes[1:], strict=False)
    ]


def detect(model, text: str, *, assume_english=False) -> dict:
    """Return labels with half-open Unicode offsets. A declined text gets no verdict."""
    prepared, parts = tokenize(text, model.tokenizer, Preprocessor())
    language = None
    if parts and not assume_english:
        language = document_language("\n\n".join(part.text for part in parts))
        if language != "english":
            prepared["status"] = "unsupported_language"
            parts = []
    counts = np.zeros(3, np.int64)
    details = []
    for part in parts:
        chars = decisions(part, model.features(part.ids), model.crf)
        counts += np.bincount(chars, minlength=3)
        details.append({"text": part.text, "segments": regions(part, chars)})
    _, score, verdict = document_attribution(counts)
    return {
        "verdict": verdict,
        "ai_share": score,
        "character_counts": dict(zip(LABELS, counts.tolist(), strict=True)),
        "status": prepared["status"],
        "coverage": prepared["coverage"],
        "findings": prepared["findings"],
        "language": language,
        "passages": details,
    }


def score_batch(model, processor, rows):
    """One benchmark batch. Features depend only on text and tokenizer."""
    prepared = [tokenize(row["text"], model.tokenizer, processor)[1] for row in rows]
    features = iter(model.features_many([p.ids for parts in prepared for p in parts]))
    for row, parts in zip(rows, prepared, strict=True):
        counts = np.zeros(3, np.int64)
        matrix = np.zeros((3, 4), np.int64)
        localized = row["split"] == "test" and row["origin"] == "output"
        for part in parts:
            chars = decisions(part, next(features), model.crf)
            counts += np.bincount(chars, minlength=3)
            if localized:
                gold = project_gold(part.text, part.source_map, row["text"], row["spans"])
                mask = np.fromiter((not c.isspace() for c in part.text), bool, len(part.text))
                matrix += sentence_confusion(part.text, gold, chars, mask)[0]
        _, score, verdict = document_attribution(counts)
        if verdict is None:
            raise ValueError(f"Preprocessing declined benchmark document {row['document_id']}")
        yield {
            "document_id": row["document_id"],
            "score": score,
            "verdict": verdict,
            "sentence_confusion": matrix.ravel().tolist() if localized else None,
        }
