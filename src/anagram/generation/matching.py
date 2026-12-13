"""Assign authorship to a target clause using the human source clauses visible to its writer."""

import os
import unicodedata
from collections import Counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .boundaries import ANCHOR

ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_ENCODER_TOKENS = 256
TOKEN_VECTOR_BATCH = 32


def bounded_literal(needle, text):
    start = text.find(needle)
    while start >= 0:
        end = start + len(needle)
        left = start == 0 or not (text[start - 1].isalnum() and needle[0].isalnum())
        right = end == len(text) or not (text[end].isalnum() and needle[-1].isalnum())
        if left and right:
            return True
        start = text.find(needle, start + 1)
    return False


class Embeddings:
    def __init__(self):
        self.device = os.getenv("MATCH_DEVICE", "cpu")
        torch.set_num_threads(int(os.getenv("MATCH_THREADS", "6")))
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER_ID, revision=ENCODER_REVISION)
        self.model = (
            AutoModel.from_pretrained(ENCODER_ID, revision=ENCODER_REVISION).to(self.device).eval()
        )
        self.cache = {}
        self.batch = int(os.getenv("MATCH_BATCH", "48"))

    def encode(self, texts):
        needed = sorted(set(texts) - self.cache.keys(), key=lambda t: (len(t), t))
        for pos in range(0, len(needed), self.batch):
            batch = needed[pos : pos + self.batch]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_ENCODER_TOKENS,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                h = self.model(**enc).last_hidden_state.float()
                mask = enc.attention_mask.unsqueeze(-1)
                v = (
                    torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1), dim=1)
                    .cpu()
                    .numpy()
                )
            self.cache.update(zip(batch, v, strict=True))
        return np.stack([self.cache[t] for t in texts])


def ngrams(items, width):
    if not items:
        return Counter()
    width = min(width, len(items))
    return Counter(tuple(items[i : i + width]) for i in range(len(items) - width + 1))


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class Sources:
    def __init__(self, parts, encoder):
        # Content order fixes numerical ties even if the source is permuted.
        witnesses = {}
        for ref, text, offsets in parts:
            for a, b in offsets:
                s = text[a:b].strip()
                if s:
                    left = a + len(text[a:b]) - len(text[a:b].lstrip())
                    witnesses.setdefault(s, (ref, left, left + len(s)))
        self.texts = sorted(witnesses)
        self.witnesses = [witnesses[s] for s in self.texts]
        self.vec = encoder.encode(self.texts) if self.texts else None
        self.copy_candidates = {}
        self.locations = {}
        self.source_tokens = []
        for i, s in enumerate(self.texts):
            found = list(ANCHOR.finditer(s))
            tokens = tuple(m.group() for m in found)
            self.source_tokens.append((tokens, [(m.start(), m.end()) for m in found]))
            for position, token in enumerate(tokens):
                self.locations.setdefault(token, []).append((i, position))
            if tokens:
                self.copy_candidates.setdefault(tokens[0], []).append(i)

    def copied_clause(self, target):
        """Find a literal factor of a sequence of complete source clauses.

        The first and last pieces can stop inside a human clause because Haiku
        may move its target boundaries. Internal pieces must be whole clauses.
        There is no skip within a piece and no reassignment of a source budget.
        """
        tokens = tuple(ANCHOR.findall(target))
        if not tokens:
            return []
        previous = {0: None}
        for pos, token in enumerate(tokens):
            if pos not in previous:
                continue
            options = (
                self.locations.get(token, ())
                if pos == 0
                else ((idx, 0) for idx in self.copy_candidates.get(token, ()))
            )
            for idx, lo in options:
                src, chars = self.source_tokens[idx]
                take = min(len(src) - lo, len(tokens) - pos)
                end = pos + take
                if end in previous or src[lo : lo + take] != tokens[pos:end]:
                    continue
                ref, base, _ = self.witnesses[idx]
                piece = (idx, ref, base + chars[lo][0], base + chars[lo + take - 1][1])
                previous[end] = (pos, piece)
                if end == len(tokens):
                    chain = []
                    while end:
                        end, p = previous[end]
                        chain.append(p)
                    return chain[::-1]
        return []


def vectors(encoder, texts):
    result = {}
    ordered = sorted(set(texts), key=lambda text: (len(text), text))
    for start in range(0, len(ordered), TOKEN_VECTOR_BATCH):
        strings = ordered[start : start + TOKEN_VECTOR_BATCH]
        batch = encoder.tokenizer(
            strings,
            padding=True,
            truncation=True,
            max_length=MAX_ENCODER_TOKENS,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        special = batch.pop("special_tokens_mask")
        mask = batch["attention_mask"].bool() & ~special.bool()
        with torch.inference_mode():
            hidden = encoder.model(**batch.to(encoder.device)).last_hidden_state
            unit = torch.nn.functional.normalize(hidden, dim=-1).cpu().numpy()
        for i, text in enumerate(strings):
            result[text] = unit[i][mask[i].numpy()]
    return result


def target_precision(target, source):
    if not len(target) or not len(source):
        return -1.0
    return float(np.clip(target @ source.T, -1, 1).max(axis=1).mean())


def spans_of(result):
    spans = []
    for a, b, lab, witness in result:
        pieces = witness if isinstance(witness, list) else ([witness] if witness else [])
        ref, lo, hi = pieces[0] if pieces else (None, None, None)
        spans.append(
            dict(
                start=a,
                end=b,
                label=lab,
                source_part=ref,
                source_start=lo,
                source_end=hi,
                human_witnesses=[dict(part=i, start=start, end=end) for i, start, end in pieces],
            )
        )
    return spans
