"""Segment pretraining, Repeat2 fine-tuning and boundary crops for Qwen3.5."""

from __future__ import annotations

import json
import sys

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from transformers import Qwen3_5TextConfig

from ..detector.decode import _windows
from ..detector.qwen import QwenDetector, QwenInference, qwen_module, window_batch
from .common import (
    cosine,
    export,
    load_state,
    log_step,
    loss_mean,
    restore,
    resume,
    save_progress,
    save_state,
    selection,
    trainable,
)
from .prepare import crop_batches
from .targets import IGNORE, window_targets

TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def pretrained_text(path, device):
    qwen = qwen_module(device)
    config = Qwen3_5TextConfig(**json.loads((path / "config.json").read_text())["text_config"])
    config.use_cache = False
    config._attn_implementation = "sdpa"
    model = qwen.Qwen3_5TextModel(config).to(
        torch.bfloat16 if device.type == "cuda" else torch.float32
    )
    tensors = {}
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as file:
            for key in file.keys():
                if key.startswith("model.language_model."):
                    tensors[key.removeprefix("model.language_model.")] = file.get_tensor(key)
    model.load_state_dict(tensors, strict=True)
    return model


def adapt(backbone, rank):
    return get_peft_model(
        backbone,
        LoraConfig(
            r=rank, lora_alpha=2 * rank, target_modules=TARGETS, lora_dropout=0.0, bias="none"
        ),
    )


def visit_windows(corpus, stage, epoch, seed, batch_size):
    # Give long and short passages one draw each. Rotate a seeded starting window across epochs.
    gen = np.random.default_rng([seed, stage])
    selected = []
    for i, p in enumerate(corpus):
        windows = _windows(len(p.ids), 512, 256)
        start = gen.integers(len(windows))
        a, b = windows[(start + epoch) % len(windows)]
        selected.append((i, a, b))
    gen = np.random.default_rng([seed, stage, epoch])
    gen.shuffle(selected)
    # Length grouping limits pad overhead. Shuffle the resulting optimizer minibatches.
    batches = []
    for start in range(0, len(selected), batch_size * 32):
        pool = sorted(selected[start : start + batch_size * 32], key=lambda t: t[2] - t[1])
        batches.extend(pool[i : i + batch_size] for i in range(0, len(pool), batch_size))
    gen.shuffle(batches)
    return batches


def targets(batch, device):
    labels = np.full((len(batch), max(len(t) for t, _, _ in batch)), IGNORE, dtype=np.int64)
    shares, mixes = [], []
    for i, (_, gold, tallies) in enumerate(batch):
        labels[i, : len(gold)] = gold
        share, mixed = window_targets(gold, tallies)
        shares.append(share)
        mixes.append(mixed)
    return tuple(torch.as_tensor(t, device=device) for t in (shares, labels, mixes))


def update(net, optimizer, batch, pad, copies, micro, device):
    share, labels, mix = targets(batch, device)
    den = [t.ne(IGNORE).sum().clamp_min(1) for t in (share, labels, mix)]
    optimizer.zero_grad(set_to_none=True)
    value = torch.zeros((), device=device)
    for start in range(0, len(batch), micro):
        chunk = batch[start : start + micro]
        end = start + len(chunk)
        tensors = window_batch([s[0] for s in chunk], copies, pad, device)
        segment, token, mixed = net(*tensors, copies)
        loss = loss_mean(segment, share[start:end], den[0])
        if copies == 2:
            width = max(len(s[0]) for s in chunk)
            loss = loss + loss_mean(token[:, :width], labels[start:end, :width], den[1])
            loss = loss + loss_mean(mixed, mix[start:end], den[2])
        loss.backward()
        value += loss.detach()
    torch.nn.utils.clip_grad_norm_(
        [p for p in net.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return value


def stage_batches(phase, cfg, epoch, corpus, cache):
    if phase == 3:
        for group in crop_batches(cache / "train.parquet", epoch, cfg.crop_seed, cfg.batch_size):
            yield [r[1] for r in group]
    else:
        for windows in visit_windows(corpus, phase, epoch, cfg.seed, cfg.batch_size):
            yield [corpus[i].window(start, end) for i, start, end in windows]


def fit_stage(phase, net, tok, cfg, corpus, dev, cache, state, device):
    name = {1: "segment", 2: "repeat2", 3: "crops"}[phase]
    epochs = {1: 1, 2: cfg.schedule_epochs, 3: cfg.crop_epochs}[phase]
    micro = cfg.crop_microbatch if phase == 3 else cfg.microbatch
    copies = 1 if phase == 1 else 2
    if phase == 3:
        optimizer = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad],
            lr=cfg.crop_learning_rate,
            weight_decay=0.01,
            fused=device.type == "cuda",
        )
    else:
        adapter = [p for p in net.backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": adapter, "lr": cfg.learning_rate},
                {"params": net.heads.parameters(), "lr": cfg.learning_rate * 3},
            ],
            betas=(0.9, 0.98),
            eps=1e-6,
            weight_decay=0.01,
            fused=device.type == "cuda",
        )
    restart = state / f"qwen-{name}.pt"
    best, selected, stale = -1.0, 0, 0
    start = skip = 0
    if restart.exists():
        info = resume(restart, net, optimizer, device)
        start, skip = info["epoch"], info["batch"]
        best, selected, stale = info["best"], info["selected"], info["stale"]

    def checkpoint(epoch, batch):
        save_progress(
            restart,
            net,
            optimizer,
            device,
            epoch=epoch,
            batch=batch,
            best=best,
            selected=selected,
            stale=stale,
        )

    for epoch in range(start, epochs):
        if phase == 2 and stale >= cfg.patience:
            break
        net.train()
        batches = list(stage_batches(phase, cfg, epoch, corpus, cache))
        count = len(batches)
        for b, batch in enumerate(batches):
            if epoch == start and b < skip:
                continue
            if phase != 3:
                scale = cosine(epoch * count + b, epochs * count, 0.04)
                for group, mult in zip(optimizer.param_groups, (1, 3), strict=True):
                    group["lr"] = cfg.learning_rate * mult * scale
            loss = update(net, optimizer, batch, tok.pad_token_id, copies, micro, device)
            log_step(name, epoch, b + 1, count, loss)
            if (b + 1) % 100 == 0:
                checkpoint(epoch, b + 1)
        if phase != 1:
            net.eval()
            score = selection(QwenInference(net, tok, device, micro), dev)
            stale = 0 if score >= best + cfg.minimum_improvement else stale + 1
            if score > best:
                selected = epoch + 1
                best = score
                save_state(state / f"{name}-{selected}.pt", trainable(net))
            print(
                f"{name}  epoch {epoch + 1}  selection token macro-F1 {score:.6f}",
                file=sys.stderr,
                flush=True,
            )
        checkpoint(epoch + 1, 0)
    if phase != 1:
        restore(net, load_state(state / f"{name}-{selected}.pt"))
    return selected, best


def train(cfg, base, tok, train, dev, cache, state, dest, device, smoke):
    parent = state / "repeat2"
    if not parent.exists():
        torch.manual_seed(cfg.seed)
        net = QwenDetector(adapt(pretrained_text(base, device), cfg.rank)).to(device)
        fit_stage(1, net, tok, cfg, train, dev, cache, state, device)
        net.backbone = adapt(net.backbone.merge_and_unload(), cfg.rank)
        epoch, score = fit_stage(2, net, tok, cfg, train, dev, cache, state, device)
        net.backbone = net.backbone.merge_and_unload()
        export(net, tok, cfg, parent, epoch, score)
        del net
    torch.manual_seed(cfg.crop_seed)
    net = QwenInference.load(parent, tok, device).model
    net.backbone = adapt(net.backbone, cfg.crop_rank)
    epoch, score = fit_stage(3, net, tok, cfg, train, dev, cache, state, device)
    net.backbone = net.backbone.merge_and_unload()
    export(net, tok, cfg, dest, epoch, score)
