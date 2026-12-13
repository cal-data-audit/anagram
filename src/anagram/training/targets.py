"""Token supervision and character-mass targets shared by both architectures."""

from dataclasses import dataclass

import numpy as np

from ..detector.decode import _windows
from ..preprocessing.integration import original_coordinates, prepare_record
from ..sources.readers import digest

LABELS = ("H", "AA", "AG")
IGNORE = -100


@dataclass
class Passage:
    document_id: str
    original: bool
    ids: np.ndarray
    labels: np.ndarray
    tallies: np.ndarray
    text: str = ""
    offsets: np.ndarray | None = None

    def window(self, start, end):
        return self.ids[start:end], self.labels[start:end], self.tallies[start:end]

    @property
    def stratum(self):
        """Passage group for decoder fitting, separate from document attribution."""
        h, aa, ag = self.tallies.sum(axis=0, dtype=np.int64)
        n = h + aa + ag
        if n == 0:
            return "unresolved"
        if h / n >= 0.90:
            return "mostly_human"
        if (ag + 0.5 * aa) / n >= 0.80:
            return "mostly_generated"
        return "mixed"


def encode(row, text, spans, tokenizer):
    """Supervise only nonblank tokens wholly contained in one known class."""
    chars = np.full(len(text), -1, dtype=np.int8)
    for span in spans:
        if span["label"] is not None:
            chars[span["start"] : span["end"]] = LABELS.index(span["label"])
    tokens = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=False
    )
    ids = np.asarray(tokens["input_ids"], dtype=np.int32)
    offsets = np.asarray(tokens["offset_mapping"], dtype=np.int32).reshape(-1, 2)
    if not len(ids):
        raise ValueError("A prepared passage has no tokens")
    a, b = offsets.T
    changes = np.r_[0, np.cumsum(chars[1:] != chars[:-1])]
    first = np.minimum(a, len(chars) - 1)
    last = np.maximum(0, b - 1)
    solid = np.r_[0, np.cumsum(np.fromiter((not c.isspace() for c in text), bool, len(text)))]
    valid = (
        (a < b) & (chars[first] >= 0) & (changes[first] == changes[last]) & (solid[b] > solid[a])
    )
    valid &= ~np.isin(ids, tokenizer.all_special_ids)
    labels = np.where(valid, chars[first], IGNORE).astype(np.int8)
    # Gaps belong to the preceding token. Repeated start offsets are allowed.
    edges = np.r_[0, offsets[1:, 0], len(text)]
    tallies = np.stack([np.diff(np.r_[0, np.cumsum(chars == c)][edges]) for c in range(3)], axis=1)
    return Passage(
        row["document_id"],
        row["origin"] == "original",
        ids,
        labels,
        tallies.astype(np.int32),
        text,
        offsets,
    )


def window_targets(gold, tallies):
    counts = tallies.sum(axis=0, dtype=np.int64)
    total = counts.sum()
    share = round(14 * (counts[2] + 0.5 * counts[1]) / total) if total else IGNORE
    votes = np.bincount(gold[gold >= 0], minlength=3)
    n = votes.sum()
    mixed = int(100 * (n - votes.max()) > 15 * n) if n else IGNORE
    return share, mixed


def clip_spans(spans, start, end):
    return [
        dict(start=max(s["start"], start) - start, end=min(s["end"], end) - start, label=s["label"])
        for s in spans
        if s["start"] < end and s["end"] > start
    ]


def crop_window(passage, boundary, fraction, seed):
    n = len(passage.ids)
    if boundary is None:
        windows = _windows(n, 512, 256)
        a, b = windows[seed % len(windows)]
    else:
        token = min(n - 1, int(np.searchsorted(passage.offsets[:, 1], boundary, side="right")))
        width = min(n, 512)
        a = max(0, min(n - width, token - round(fraction * (width - 1))))
        b = a + width
    return passage.window(a, b)


def prepare_document(row, plan, tokenizer, processor, epochs):
    """Prepare one document. Rotate its views across epochs while preserving its batch position."""
    raw = row["text"]
    spans = row["spans"]
    output = prepare_record({"text": raw, "annotations": spans}, processor)
    inputs = output["model_inputs"]
    if not inputs:
        raise ValueError(f"Preprocessing declined {row['document_id']}")
    targets = [
        spans if original_coordinates(p, raw) else annotation["spans"]
        for p, annotation in zip(inputs, output["annotations"], strict=True)
    ]
    parts = [encode(row, p["text"], s, tokenizer) for p, s in zip(inputs, targets, strict=True)]
    visits = []
    if plan is not None:
        seed = int(plan["seed"], 16)
        crops = sorted(plan["crops"], key=lambda c: c["rank"])
        for epoch in range(epochs):
            phase = (seed + epoch) % (len(crops) + 1)
            i = crops[0]["parent_passage"] if crops else (seed + epoch) % len(parts)
            p = parts[i]
            anchor = crops[0]["start"] + crops[0]["boundary"] if crops else None
            fraction = anchor / len(p.text) if crops else None
            parent = crop_window(p, anchor, fraction, seed + epoch)
            if not (parent[1] >= 0).any():
                continue
            sample = parent
            cropped = False
            if phase:
                crop = crops[phase - 1]
                a, b = crop["start"], crop["end"]
                text = p.text[a:b]
                if (
                    crop["parent_passage"] != i
                    or crop["boundary"] + a != anchor
                    or digest(text) != crop["sha256"]
                ):
                    raise ValueError(f"Invalid crop for {row['document_id']}")
                alternative = encode(row, text, clip_spans(targets[i], a, b), tokenizer)
                candidate = crop_window(
                    alternative, crop["boundary"], crop["boundary_fraction"], seed
                )
                if all(
                    LABELS.index(crop[s]) in candidate[1] for s in ("left_label", "right_label")
                ):
                    sample = candidate
                    cropped = True
            visits.append((epoch, len(parent[0]), cropped, sample))
    return [p for p in parts if (p.labels >= 0).any()], visits
