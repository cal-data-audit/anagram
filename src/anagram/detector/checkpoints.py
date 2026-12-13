"""Load a released checkpoint or a local training output."""

import json
from pathlib import Path

REPOSITORY = "CoderBak/anagram-detectors"
REVISIONS = {
    "anagram-0.4b": "cb4029e8152413833be102696b84b33e93f674e5",
    "anagram-0.8b": "6c747abdd17b4c8f227405fa1674f9dc374ef79b",
}


def checkpoint_path(model: str | Path) -> Path:
    if str(model) in REVISIONS:
        from huggingface_hub import constants, snapshot_download

        return Path(
            snapshot_download(
                REPOSITORY,
                revision=REVISIONS[str(model)],
                local_files_only=constants.HF_HUB_OFFLINE,
                allow_patterns=[
                    "model.json",
                    "crf.json",
                    "head.safetensors",
                    "tokenizer/*",
                    "backbone/*",
                ],
            )
        )
    path = Path(model).expanduser()
    if not (path / "model.json").is_file():
        raise ValueError(f"Expected a detector directory or one of {', '.join(REVISIONS)}")
    return path


def load_model(model="anagram-0.4b", device=None, *, graphs=False):
    import torch
    from transformers import AutoTokenizer

    path = checkpoint_path(model)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError(
            "CUDA inference requires bfloat16 support. Use --device cpu on this machine."
        )
    meta = json.loads((path / "model.json").read_text())
    if (meta["window"], meta["stride"], meta["document_fraction_basis"]) != (
        512,
        256,
        "all_labeled_characters",
    ):
        raise ValueError("Expected 512-token windows, 256 stride and all-character attribution.")
    tok = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
    tok.model_max_length = 10**9
    if meta["architecture"] == "modernbert":
        from .ettin import Ettin

        net = Ettin.load(path, tok, device, graphs=graphs)
    elif meta["architecture"] == "qwen3_5_text":
        from .qwen import QwenInference

        net = QwenInference.load(path, tok, device)
    else:
        raise ValueError(f"Unknown model architecture {meta['architecture']}")
    net.crf = json.loads((path / "crf.json").read_text())
    net.meta = meta
    return net
