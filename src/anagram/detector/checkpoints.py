"""Load a released checkpoint or a local training output."""

import json
from pathlib import Path

REPOSITORY = "cal-data-audit/anagram-detector"
REVISIONS = {
    "anagram-0.4b": "68493e3c88e4ff439c3d73a3d28a55f0ba00657c",
    "anagram-0.8b": "6d06a7d82b291b8aea67d1bafd844981b0945857",
}


def config_path(folder: Path) -> Path:
    """Find the detector configuration, including older local exports."""
    for filename in ("config.json", "model.json"):
        path = folder / filename
        if path.is_file():
            return path
    raise ValueError(f"Expected a detector directory or one of {', '.join(REVISIONS)}")


def checkpoint_path(model: str | Path) -> Path:
    if str(model) in REVISIONS:
        from huggingface_hub import constants, snapshot_download

        return Path(
            snapshot_download(
                REPOSITORY,
                revision=REVISIONS[str(model)],
                local_files_only=constants.HF_HUB_OFFLINE,
                allow_patterns=[
                    "config.json",
                    "crf.json",
                    "head.safetensors",
                    "tokenizer/*",
                    "backbone/*",
                ],
            )
        )
    path = Path(model).expanduser()
    config_path(path)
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
    meta = json.loads(config_path(path).read_text(encoding="utf-8"))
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
