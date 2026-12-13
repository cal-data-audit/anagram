"""Score target and human source passages with the frozen SuperPAL checkpoint."""

import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "biu-nlp/superpal"
REVISION = "a0383eaa3520d4fae7780f25d63fb5c84eb0694d"


class Alignment:
    def __init__(self):
        self.device = os.getenv("ALIGN_DEVICE", "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                MODEL, revision=REVISION, torch_dtype=torch.bfloat16
            )
            .to(self.device)
            .eval()
        )
        self.aligned = self.model.config.label2id["aligned"]

    def score(self, pairs):
        unique = sorted(set(pairs), key=lambda p: (len(p[0]) + len(p[1]), p))
        scores = {}
        for i in range(0, len(unique), 24):
            batch = unique[i : i + 24]
            targets, sources = zip(*batch, strict=True)
            tokens = self.tokenizer(
                list(targets),
                list(sources),
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            with torch.inference_mode():
                logits = self.model(**tokens.to(self.device)).logits
                values = logits.float().softmax(-1)[:, self.aligned].cpu().tolist()
            scores.update(zip(batch, values, strict=True))
        return scores
