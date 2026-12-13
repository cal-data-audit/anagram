"""Fine-tune Ettin on all windows and then on rotating boundary views."""

from __future__ import annotations

import math
import sys

import numpy as np
import torch
from torch import nn
from transformers import AutoModel

from ..detector.decode import _windows
from ..detector.ettin import Ettin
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


class Encoder(nn.Module):
    def __init__(self, base, revision=None):
        super().__init__()
        self.backbone, info = AutoModel.from_pretrained(
            base,
            revision=revision,
            attn_implementation="sdpa",
            dtype=torch.float32,
            output_loading_info=True,
        )
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete encoder weights: {info}")
        width = self.backbone.config.hidden_size
        self.heads = nn.ModuleDict(
            {
                "token_head": nn.Linear(width, 3, bias=False),
                "segment_head": nn.Linear(width, 15),
                "mixed_head": nn.Linear(width, 2),
            }
        )
        for head in self.heads.values():
            nn.init.normal_(head.weight, std=self.backbone.config.initializer_range)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    def forward(self, ids, mask):
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
            hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        hidden = hidden.float()
        return (
            self.heads["token_head"](hidden),
            self.heads["segment_head"](hidden[:, 0]),
            self.heads["mixed_head"](hidden[:, 0]),
        )


def tensors(batch, tokenizer, device):
    width = max(len(sample[0]) for sample in batch) + 2
    ids = np.full((len(batch), width), tokenizer.pad_token_id, dtype=np.int64)
    labels = np.full_like(ids, IGNORE)
    mask = np.zeros_like(ids)
    shares, mixed = [], []
    for i, (tokens, gold, tallies) in enumerate(batch):
        n = len(tokens)
        ids[i, 0] = tokenizer.cls_token_id
        ids[i, 1 : n + 1] = tokens
        ids[i, n + 1] = tokenizer.sep_token_id
        mask[i, : n + 2] = 1
        labels[i, 1 : n + 1] = gold
        share, mix = window_targets(gold, tallies)
        shares.append(share)
        mixed.append(mix)
    return tuple(torch.as_tensor(x, device=device) for x in (ids, mask, labels, shares, mixed))


def update(model, optimizer, batch, tokenizer, device, microbatch):
    ids, mask, *targets = tensors(batch, tokenizer, device)
    denominators = [t.ne(IGNORE).sum().clamp_min(1) for t in targets]
    value = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(batch), microbatch):
        section = slice(start, start + microbatch)
        outputs = model(ids[section], mask[section])
        loss = sum(
            loss_mean(output, target[section], n)
            for output, target, n in zip(outputs, targets, denominators, strict=True)
        )
        loss.backward()
        value += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return value


def optimizer_for(model, rate):
    groups = []
    for module, mult in ((model.backbone, 1.0), (model.heads, 5.0)):
        for decay in (True, False):
            params = [p for p in module.parameters() if (p.ndim > 1) == decay]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": rate * mult,
                        "mult": mult,
                        "weight_decay": 0.01 if decay else 0.0,
                    }
                )
    return torch.optim.AdamW(
        groups, lr=rate, betas=(0.9, 0.98), eps=1e-6, fused=next(model.parameters()).is_cuda
    )


def window_batches(passages, windows, cfg, epoch):
    order = np.random.default_rng([cfg.seed, epoch]).permutation(len(windows))
    for start in range(0, len(windows), cfg.batch_size):
        yield [
            passages[i].window(a, b)
            for i, a, b in (windows[j] for j in order[start : start + cfg.batch_size])
        ]


def plateau(scores, cfg):
    n = cfg.patience
    return len(scores) > n and max(scores[-n:]) < max(scores[:-n]) + cfg.minimum_improvement


def train(cfg, base, tok, train, dev, cache, state, dest, device, smoke):
    torch.manual_seed(cfg.seed)
    net = Encoder(base).to(device)
    windows = [(i, a, b) for i, p in enumerate(train) for a, b in _windows(len(p.ids), 512, 256)]
    count = math.ceil(len(windows) / cfg.batch_size)
    winner = None
    best = -1.0
    for cropping in (False, True):
        name = "crops" if cropping else "windows"
        rate = cfg.crop_learning_rate if cropping else cfg.learning_rate
        micro = cfg.crop_microbatch if cropping else cfg.microbatch
        optimizer = optimizer_for(net, rate)
        restart = state / f"ettin-{name}.pt"
        epoch = 0
        scores = []
        selected = 0
        if restart.exists():
            progress = resume(restart, net, optimizer, device)
            epoch = progress["epoch"]
            scores = progress["scores"]
            best = progress["best"]
            selected = progress["selected"]
            winner = state / progress["winner"]
        elif cropping:
            torch.manual_seed(cfg.crop_seed)
        while True:
            if cropping:
                if epoch >= cfg.crop_epochs:
                    break
                batches = [
                    [item[1] for item in batch]
                    for batch in crop_batches(
                        cache / "train.parquet", epoch, cfg.crop_seed, cfg.batch_size
                    )
                ]
                total = len(batches)
            else:
                if (smoke and epoch) or plateau(scores, cfg):
                    break
                torch.manual_seed(cfg.seed + epoch)
                batches = window_batches(train, windows, cfg, epoch)
                total = count
            net.train()
            for b, batch in enumerate(batches):
                if not cropping:
                    scale = cosine(epoch * count + b, cfg.schedule_epochs * count, 0.08)
                    for group in optimizer.param_groups:
                        group["lr"] = rate * group["mult"] * scale
                loss = update(net, optimizer, batch, tok, device, micro)
                log_step(name, epoch, b + 1, total, loss)
            net.eval()
            view = Ettin(net.backbone, tok, net.heads.state_dict(), device, cfg.batch_size)
            score = selection(view, dev)
            scores.append(score)
            epoch += 1
            if score > best:
                selected, best = epoch, score
                winner = state / f"ettin-{name}-{selected}.pt"
                save_state(winner, trainable(net))
            print(
                f"{name}  epoch {epoch}  selection token macro-F1 {score:.6f}",
                file=sys.stderr,
                flush=True,
            )
            if not smoke:
                save_progress(
                    restart,
                    net,
                    optimizer,
                    device,
                    epoch=epoch,
                    scores=scores,
                    best=best,
                    selected=selected,
                    winner=winner.name,
                )
        del optimizer
        restore(net, load_state(winner))
    export(net, tok, cfg, dest, selected, best)
