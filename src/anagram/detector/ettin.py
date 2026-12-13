"""Ettin encoder with overlapping token windows."""

import numpy as np
import torch
from safetensors.torch import load_file

from .decode import _PHI, _windows


class Ettin:
    def __init__(self, backbone, tokenizer, heads, device, batch_size=32):
        self.device = torch.device(device)
        self.backbone = backbone.to(self.device).eval()
        self.tokenizer = tokenizer
        self.heads = {k: v.detach().float().to(self.device) for k, v in heads.items()}
        self.batch_size = batch_size
        self.meta = {"window": 512, "stride": 256}

    @classmethod
    def load(cls, path, tokenizer, device, *, graphs=False):
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(path / "backbone", attn_implementation="sdpa").float()
        if device.type == "cuda":
            for layer in backbone.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.to(dtype=torch.bfloat16)
        model = cls(backbone, tokenizer, load_file(path / "head.safetensors"), device)
        if graphs and device.type == "cuda":
            capture_windows(model)
        return model

    def features_many(self, sequences):
        return (self.features(ids) for ids in sequences)

    @torch.inference_mode()
    def features(self, ids):
        """Per token: three token logits and three segment log-priors, averaged over the windows that contain the
        token [N, 6], and the mixed-authorship log-odds, weighted towards each window's centre [N]."""
        n = len(ids)
        tok, seg = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
        count, mix, mix_weight = (
            np.zeros(n, np.float32),
            np.zeros(n, np.float32),
            np.zeros(n, np.float32),
        )
        windows = _windows(n, self.meta["window"], self.meta["stride"])
        cls, sep, pad = (
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.pad_token_id,
        )
        linear = torch.nn.functional.linear
        for k in range(0, len(windows), self.batch_size):
            batch = windows[k : k + self.batch_size]
            width = max(b - a for a, b in batch) + 2
            input_ids = np.full((len(batch), width), pad, np.int64)
            mask = np.zeros((len(batch), width), np.int64)
            for r, (a, b) in enumerate(batch):
                (
                    input_ids[r, 0],
                    input_ids[r, 1 : b - a + 1],
                    input_ids[r, b - a + 1],
                ) = cls, ids[a:b], sep
                mask[r, : b - a + 2] = 1
            input_ids, mask = (
                torch.from_numpy(input_ids).to(self.device),
                torch.from_numpy(mask).to(self.device),
            )
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                hidden = self.backbone(input_ids=input_ids, attention_mask=mask).last_hidden_state
            hidden = hidden.float()
            token_logits = linear(hidden, self.heads["token_head.weight"]).cpu().numpy()
            first = hidden[:, 0]  # the window-level heads read the [CLS] position
            segment = linear(
                first,
                self.heads["segment_head.weight"],
                self.heads["segment_head.bias"],
            )
            mixed = linear(first, self.heads["mixed_head.weight"], self.heads["mixed_head.bias"])
            prior = torch.softmax(segment, -1).cpu().numpy().astype(np.float64) @ _PHI.T
            log_prior = np.log(np.maximum(prior / prior.sum(1, keepdims=True), 1e-6)).astype(
                np.float32
            )
            log_odds = (mixed[:, 1] - mixed[:, 0]).cpu().numpy()
            for r, (a, b) in enumerate(batch):
                size = b - a
                tok[a:b] += token_logits[r, 1 : size + 1]
                seg[a:b] += log_prior[r]
                count[a:b] += 1
                centre = 1 - np.abs(np.arange(size) - (size - 1) / 2) / ((size + 1) / 2)
                mix[a:b] += centre * log_odds[r]
                mix_weight[a:b] += centre
        c = np.maximum(count, 1)[:, None]
        result = (
            np.concatenate([tok / c, seg / c], 1),
            mix / np.maximum(mix_weight, 1e-6),
        )
        return result


def capture_windows(net):
    """Replay full windows with fixed CUDA graphs on compatible ModernBERT encoders."""
    module = net.backbone
    if not hasattr(module, "_update_attention_mask"):
        return
    original = module.forward
    get_masks = module._update_attention_mask
    cache = {}

    def forward(input_ids, attention_mask):
        b, w = input_ids.shape
        if w != net.meta["window"] + 2 or not 1 <= b <= 6:
            return original(input_ids=input_ids, attention_mask=attention_mask)
        key = (b, w)
        if key not in cache:
            # _windows always produces full-width windows in this branch.
            assert bool(attention_mask.all())
            ids = input_ids.clone()
            mask = attention_mask.clone()
            masks = get_masks(mask, False)
            stream = torch.cuda.Stream(device=net.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                original(input_ids=ids, attention_mask=mask)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            module._update_attention_mask = lambda attention_mask, output_attentions: masks
            try:
                with torch.cuda.graph(graph):
                    output = original(input_ids=ids, attention_mask=mask)
            finally:
                module._update_attention_mask = get_masks
            cache[key] = (ids, graph, output, masks, mask)
        ids, graph, output, _, _ = cache[key]
        ids.copy_(input_ids)
        graph.replay()
        return output

    module.forward = forward
