"""Qwen3.5 Repeat2. Score the second copy with causal context from the first."""

import functools
import inspect

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from .decode import _PHI, _windows


def qwen_module(device):
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    except ImportError as exc:
        raise ImportError("Install the qwen extra in a separate environment.") from exc
    # Transformers chooses the installed FLA implementation at import time.
    # Its Triton kernels require CUDA. Dispatch full sequences on the input
    # tensor so a CPU checkpoint is safe even in the CUDA environment.
    if getattr(qwen.torch_chunk_gated_delta_rule, "_anagram_dispatch", False):
        return qwen
    reference_delta = inspect.unwrap(qwen.torch_chunk_gated_delta_rule)
    reference_conv = inspect.unwrap(qwen.causal_conv1d_fn)

    @functools.wraps(reference_delta)
    def delta(query, *args, **kwargs):
        if not query.is_cuda:
            return reference_delta(query, *args, **kwargs)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        return chunk_gated_delta_rule(query, *args, **kwargs)

    @functools.wraps(reference_conv)
    def convolution(hidden_states, weight, bias=None, activation=None, **kwargs):
        if not hidden_states.is_cuda:
            return reference_conv(hidden_states, weight, bias, activation, **kwargs)
        from fla.modules.causal_conv1d import causal_conv1d

        values, _ = causal_conv1d(
            hidden_states.transpose(1, 2), weight=weight, bias=bias, activation=activation
        )
        return values.transpose(1, 2)

    delta._anagram_dispatch = True
    qwen.torch_chunk_gated_delta_rule = delta
    qwen.causal_conv1d_fn = convolution
    return qwen


def window_batch(sequences, copies, pad, device):
    """Place both copies contiguously, followed by right padding of the complete sequence."""
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=np.int64)
    width = int((lengths.max() * copies + 31) // 32 * 32)
    indices = np.full((len(sequences), width), pad, dtype=np.int64)
    for row, sequence in enumerate(sequences):
        for copy in range(copies):
            start = copy * len(sequence)
            indices[row, start : start + len(sequence)] = sequence
    ids = torch.as_tensor(indices, device=device)
    lengths = torch.as_tensor(lengths, device=device)
    mask = torch.arange(width, device=device)[None, :] < (lengths * copies)[:, None]
    return ids, mask, lengths


class QwenDetector(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.hidden_size
        self.heads = nn.ModuleDict(
            {
                "token": nn.Linear(width, 3, bias=False),
                "segment": nn.Linear(width, 15),
                "mixed": nn.Linear(width, 2),
            }
        )

    def forward(self, ids, mask, lengths, copies):
        hidden = self.backbone(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        row = torch.arange(len(ids), device=ids.device)
        last = hidden[row, copies * lengths - 1].float()
        segment = self.heads["segment"](last)
        if copies == 1:
            return segment, None, None
        # Only the second copy enters the token head. The first copy still provides gradients as context.
        positions = lengths[:, None] + torch.arange(ids.shape[1] // 2, device=ids.device)
        second = hidden[row[:, None], positions.clamp_max(ids.shape[1] - 1)].float()
        outputs = (segment, self.heads["token"](second), self.heads["mixed"](last))
        return outputs


class QwenInference:
    def __init__(self, model, tokenizer, device, batch_size=8):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.meta = {
            "window": 512,
            "stride": 256,
            "document_fraction_basis": "all_labeled_characters",
        }

    @torch.inference_mode()
    def features_many(self, sequences):
        observations = []
        for ids in sequences:
            n = len(ids)
            observations.append(
                (
                    np.zeros((n, 6), np.float32),
                    np.zeros(n, np.float32),
                    np.zeros(n, np.float32),
                    np.zeros(n, np.float32),
                )
            )
        windows = [
            (i, a, b) for i, ids in enumerate(sequences) for a, b in _windows(len(ids), 512, 256)
        ]
        windows.sort(key=lambda w: w[2] - w[1])
        for start in range(0, len(windows), self.batch_size):
            group = windows[start : start + self.batch_size]
            seq = [sequences[i][a:b] for i, a, b in group]
            inputs = window_batch(seq, 2, self.tokenizer.pad_token_id, self.device)
            segment, token, mixed = self.model(*inputs, 2)
            tk = token.cpu().numpy()
            prior = segment.softmax(-1).cpu().numpy().astype(np.float64) @ _PHI.T
            logprior = np.log(np.maximum(prior / prior.sum(1, keepdims=True), 1e-6)).astype(
                np.float32
            )
            odds = (mixed[:, 1] - mixed[:, 0]).cpu().numpy()
            for j, (i, a, b) in enumerate(group):
                arr, count, m, weight = observations[i]
                n = b - a
                arr[a:b, :3] += tk[j, :n]
                arr[a:b, 3:] += logprior[j]
                count[a:b] += 1
                centre = 1 - np.abs(np.arange(n) - (n - 1) / 2) / ((n + 1) / 2)
                m[a:b] += centre * odds[j]
                weight[a:b] += centre
        fused = [
            (x / count[:, None], m / np.maximum(weight, 1e-6))
            for x, count, m, weight in observations
        ]
        return fused

    def features(self, ids):
        return self.features_many([ids])[0]

    @classmethod
    def load(cls, path, tokenizer, device):
        qwen = qwen_module(device)
        net = qwen.Qwen3_5TextModel.from_pretrained(
            path / "backbone",
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
        )
        model = QwenDetector(net).to(device).eval()
        model.heads.load_state_dict(load_file(path / "head.safetensors"))
        return cls(model, tokenizer, device)
