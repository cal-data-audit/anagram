"""Optimization, checkpoint selection and export shared by both recipes."""

from __future__ import annotations

import math
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file
from torch import nn

from ..data import atomic_file, write_json
from ..preprocessing import VERSION
from .targets import IGNORE


@dataclass(frozen=True)
class Recipe:
    architecture: str
    base: str
    revision: str
    seed: int
    batch_size: int
    microbatch: int
    learning_rate: float
    schedule_epochs: int
    patience: int
    minimum_improvement: float
    crop_seed: int
    crop_epochs: int
    crop_learning_rate: float
    crop_microbatch: int
    calibration_fpr: float
    rank: int | None = None
    crop_rank: int | None = None

    @classmethod
    def load(cls, file, smoke=False):
        cfg = cls(**yaml.safe_load(Path(file).read_text(encoding="utf8")))
        if cfg.architecture not in ("modernbert", "qwen3_5_text"):
            raise ValueError("Expected modernbert or qwen3_5_text")
        if cfg.architecture == "qwen3_5_text" and not (cfg.rank and cfg.crop_rank):
            raise ValueError("Qwen requires adapter ranks for both stages")
        if (
            min(
                cfg.batch_size,
                cfg.microbatch,
                cfg.crop_microbatch,
                cfg.schedule_epochs,
                cfg.patience,
                cfg.crop_epochs,
                cfg.learning_rate,
                cfg.crop_learning_rate,
            )
            <= 0
        ):
            raise ValueError("Batch sizes, learning rates and epoch counts must be positive")
        if not (0 <= cfg.calibration_fpr < 1 and cfg.minimum_improvement > 0):
            raise ValueError("Check the FPR and minimum improvement")
        if smoke:
            return replace(
                cfg, schedule_epochs=1, crop_epochs=1, batch_size=8, microbatch=2, crop_microbatch=2
            )
        return cfg


def loss_mean(logits, targets, denominator):
    """Each head is normalized over its supervised targets in the entire update."""
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.flatten(),
        ignore_index=IGNORE,
        reduction="sum",
    )
    return loss / denominator


def cosine(update, total, warmup_fraction):
    warmup = max(1, round(warmup_fraction * total))
    progress = min(1.0, (update - warmup) / max(1, total - warmup))
    if update < warmup:
        return (update + 1) / warmup
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def selection(view, passages):
    """Token macro-F1 from the token logits before decoder calibration."""
    cm = np.zeros((3, 3), dtype=np.int64)
    for start in range(0, len(passages), 64):
        group = passages[start : start + 64]
        features = view.features_many([p.ids for p in group])
        for p, (x, _) in zip(group, features, strict=True):
            cm += token_confusion(p.labels, x[:, :3].argmax(1))
    return macro_f1(cm)


def token_confusion(labels, predicted):
    mask = labels != IGNORE
    return np.bincount(3 * labels[mask] + predicted[mask], minlength=9).reshape(3, 3)


def macro_f1(cm):
    support = cm.sum(1)
    if not support.any():
        raise ValueError("No labeled tokens")
    f1 = 2 * cm.diagonal() / np.maximum(support + cm.sum(0), 1)
    return float(f1[support > 0].mean())


def save_state(path, state):
    with atomic_file(path) as tmp:
        torch.save(state, tmp)


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def trainable(model):
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def restore(model, weights):
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if weights.keys() != expected:
        raise ValueError("Checkpoint parameters differ from the model")
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in weights:
                p.copy_(weights[k])


def save_progress(path, model, optimizer, device, **progress):
    save_state(
        path,
        dict(
            progress,
            model=trainable(model),
            optimizer=optimizer.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        ),
    )


def resume(path, model, optimizer, device):
    state = load_state(path)
    restore(model, state.pop("model"))
    optimizer.load_state_dict(state.pop("optimizer"))
    torch.set_rng_state(state.pop("cpu_rng"))
    cuda_rng = state.pop("cuda_rng")
    if device.type == "cuda":
        torch.cuda.set_rng_state(cuda_rng, device)
    return state


def log_step(stage, epoch, step, total, loss):
    if step == 1 or step % 100 == 0 or step == total:
        print(
            f"{stage}  epoch {epoch + 1}  update {step}/{total}  loss {float(loss):.5f}",
            file=sys.stderr,
            flush=True,
        )


def export(model, tokenizer, cfg, dest, epoch, score):
    """Write a portable checkpoint directory, without optimizer state or cached text."""
    meta = {
        "format": "anagram-detector/1",
        "architecture": cfg.architecture,
        "base_model": cfg.base,
        "base_revision": cfg.revision,
        "window": 512,
        "stride": 256,
        "classes": ["human", "ai_assisted", "ai_generated"],
        "heads": ["token", "segment", "mixed"],
        "preprocessing_version": VERSION,
        "document_fraction_basis": "all_labeled_characters",
        "selected": {"epoch": epoch, "token_macro_f1": score},
    }
    if cfg.architecture == "qwen3_5_text":
        meta["copies"] = 2
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        folder = Path(scratch) / "model"
        model.backbone.config._name_or_path = cfg.base
        model.backbone.save_pretrained(folder / "backbone")
        tokenizer.save_pretrained(folder / "tokenizer")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in model.heads.state_dict().items()},
            folder / "head.safetensors",
        )
        write_json(folder / "config.json", meta)
        folder.rename(dest)
