"""Train, select, and calibrate a detector. Use a new directory per recipe."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
from huggingface_hub import constants, snapshot_download

from ..data import shards, write_json
from ..manifest import training_manifests
from ..preprocessing import VERSION
from .calibrate import fit_decoder
from .common import Recipe
from .prepare import load_passages, prepare, token_stats, tokenizer_at


def base_path(cfg, tokenizer_only=False):
    patterns = [
        "config.json",
        "tokenizer*",
        "special_tokens_map.json",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
    ]
    if not tokenizer_only:
        patterns.extend(["pytorch_model.bin", "*.safetensors", "model.safetensors.index.json"])
    return Path(
        snapshot_download(
            cfg.base,
            revision=cfg.revision,
            local_files_only=constants.HF_HUB_OFFLINE,
            allow_patterns=patterns,
        )
    )


def input_hash(training, benchmark, extra):
    h = hashlib.sha256()
    files = shards(training, "data", "train") + shards(benchmark, "data", "dev")
    if extra is not None:
        files.extend([extra, *shards(training, "requests", "train")])
        files.extend(shards(benchmark, "data", "test"))
    for path in files:
        with path.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def weights_view(cfg, dest, device):
    tok = tokenizer_at(dest / "tokenizer")
    if cfg.architecture == "modernbert":
        from safetensors.torch import load_file

        from ..detector.ettin import Ettin
        from .ettin import Encoder

        net = Encoder(dest / "backbone")
        net.heads.load_state_dict(load_file(dest / "head.safetensors"))
        return Ettin(net.backbone, tok, net.heads.state_dict(), device, cfg.batch_size)
    from ..detector.qwen import QwenInference

    return QwenInference.load(dest, tok, device)


def run(
    config: Path,
    training: Path,
    benchmark: Path,
    output: Path,
    *,
    mode="full",
    workers=4,
    device="cpu",
    extra=None,
    prepare_only=False,
):
    import fcntl

    if mode not in ("smoke", "full") or workers < 1:
        raise ValueError("Check training mode and worker count")
    if any(output.resolve().is_relative_to(d.resolve()) for d in (training, benchmark)):
        raise ValueError("Choose a work directory outside both datasets")
    train_info, _ = training_manifests(training, benchmark)
    cfg = Recipe.load(config, mode == "smoke")
    device = torch.device("cpu" if prepare_only else device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. For a CPU smoke run use --device cpu --mode smoke")
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA training requires bfloat16 support")
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif device.type != "cpu":
        raise ValueError("Choose a CPU or CUDA device")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {
            "recipe": asdict(cfg),
            "revision": train_info["version"],
            "inputs": input_hash(training, benchmark, extra),
            "mode": mode,
            "preprocessing": VERSION,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device_type": None if prepare_only else device.type,
            "extra": extra is not None,
        }
        record = output / "run.json"
        if record.is_file():
            saved = json.loads(record.read_text(encoding="utf-8"))
            if prepare_only:
                identity["device_type"] = saved["device_type"]
            if saved["device_type"] is None:
                saved["device_type"] = identity["device_type"]
            if saved != identity:
                raise ValueError(
                    "Training inputs or configuration changed. Choose a fresh output directory."
                )
        elif any(p.name != ".lock" for p in output.iterdir()):
            raise ValueError("Use an empty work directory or resume a matching run")
        write_json(record, identity)
        cache, state, dest = output / "tokens", output / "state", output / "model"
        state.mkdir(exist_ok=True)
        if (
            prepare_only
            and (output / "tokens.json").exists()
            and all(
                (cache / f"{name}.parquet").exists()
                for name in ("train", "selection", "calibration")
            )
        ):
            return cache
        if not dest.is_dir() or prepare_only:
            base = base_path(cfg, tokenizer_only=prepare_only)
            prepare(
                cache,
                base,
                training,
                benchmark,
                workers=workers,
                mode=mode,
                epochs=cfg.crop_epochs,
                extra=extra,
            )
            train, dev = (load_passages(cache / n) for n in ("train.parquet", "selection.parquet"))
            summary = {
                "train": token_stats(train),
                "selection": token_stats(dev),
                "calibration": token_stats(load_passages(cache / "calibration.parquet")),
            }
            if min(summary["train"]["supervised_tokens"]) == 0:
                raise ValueError("Training requires examples of H, AA and AG tokens")
            write_json(output / "tokens.json", summary)
            if prepare_only:
                return cache
            if cfg.architecture == "modernbert":
                from .ettin import train as fit
            else:
                from .qwen import train as fit
            fit(
                cfg,
                base,
                tokenizer_at(base),
                train,
                dev,
                cache,
                state,
                dest,
                device,
                mode == "smoke",
            )
            del train, dev
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if not (dest / "crf.json").is_file():
            print("Fitting the decoder on calibration passages", file=sys.stderr, flush=True)
            calibration = load_passages(cache / "calibration.parquet")
            view = weights_view(cfg, dest, device)
            params, stats = fit_decoder(view, calibration, cfg.seed, cfg.calibration_fpr)
            write_json(output / "calibration.json", {**token_stats(calibration), **stats})
            write_json(dest / "crf.json", params)
        print(f"Detector ready in {dest}", file=sys.stderr, flush=True)
        return dest
