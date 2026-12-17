"""Recompute AnagramBench predictions from a detector checkpoint."""

from __future__ import annotations

import hashlib
import json
import sys
from itertools import batched
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..data import examples, shards, write_parquet
from ..detector.checkpoints import config_path
from ..manifest import load_manifest, manifest_hash, role_counts
from ..preprocessing import Preprocessor

PREDICTIONS = pa.schema(
    [
        ("document_id", pa.string()),
        ("score", pa.float64()),
        ("verdict", pa.string()),
        ("sentence_confusion", pa.list_(pa.int32())),
    ]
)


def source_split(role):
    if role not in ("calibration", "test"):
        raise ValueError(f"Unknown scoring role {role}")
    return "dev" if role == "calibration" else "test"


def batches(benchmark, role):
    rows = examples(benchmark, source_split(role), roles={role})
    yield from batched(rows, 160)


def run_key(path, device, graphs):
    """Restrict restart files to a checkpoint and software configuration."""
    import torch
    import transformers

    from ..preprocessing import VERSION

    identity = hashlib.sha256()
    for piece in [
        config_path(path),
        path / "head.safetensors",
        path / "crf.json",
        *sorted((path / "tokenizer").glob("*")),
        *sorted((path / "backbone").glob("*")),
    ]:
        if piece.is_file() and not piece.name.startswith("."):
            with piece.open("rb") as f:
                identity.update(hashlib.file_digest(f, "sha256").digest())
    platform = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    identity.update(
        json.dumps(
            [
                "anagram-scores-1",
                VERSION,
                platform,
                graphs,
                torch.__version__,
                transformers.__version__,
            ]
        ).encode()
    )
    return identity.hexdigest()


def score_split(model, benchmark, split, work=None):
    from ..detector.inference import score_batch

    if split not in ("calibration", "test"):
        raise ValueError(f"Unknown split {split}")
    expected = role_counts(load_manifest(benchmark, "anagram-bench"), split)
    processor = Preprocessor()
    count = originals = 0
    for i, group in enumerate(batches(benchmark, split)):
        target = None
        if work is not None:
            identity = [
                (r["document_id"], r["role"], r["origin"], r["sha256"], r["spans"]) for r in group
            ]
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            target = work / split / f"{i:05d}-{key}.parquet"
        if target is not None and target.is_file():
            result_rows = pq.read_table(target).to_pylist()
        else:
            result_rows = list(score_batch(model, processor, group))
            if target is not None:
                write_parquet(target, result_rows, PREDICTIONS)
        for row, result in zip(group, result_rows, strict=True):
            if result["document_id"] != row["document_id"]:
                raise ValueError("Batch IDs changed. Choose a fresh output directory.")
            yield result
            count += 1
            originals += row["origin"] == "original"
        if i % 25 == 0:
            print(f"{split}  {count:,} predictions", file=sys.stderr, flush=True)
    if (count, originals) != expected:
        raise ValueError(
            f"Expected {expected[0]:,} {split} predictions including {expected[1]:,} originals, "
            f"found {count:,} with {originals:,} originals"
        )


def run(
    benchmark: Path,
    model: str,
    output: Path | None = None,
    device="cpu",
    split=None,
    graphs=False,
):
    """Score in memory, or save resumable predictions to a separate local directory."""
    from ..detector.checkpoints import checkpoint_path, load_model

    if output is not None and output.resolve().is_relative_to(benchmark.resolve()):
        raise ValueError("Choose a prediction directory outside the benchmark")
    names = [split] if split else ["calibration", "test"]
    load_manifest(benchmark, "anagram-bench")
    for name in names:
        shards(benchmark, "data", source_split(name))
    checkpoint = checkpoint_path(model)
    detector = load_model(checkpoint, device, graphs=graphs)
    work = None
    schema = PREDICTIONS
    if output is not None:
        snapshot = manifest_hash(benchmark)
        key = run_key(checkpoint, detector.device, graphs)
        scope = "full"
        metadata = {
            b"run_key": key.encode(),
            b"benchmark_manifest": snapshot.encode(),
            b"scope": scope.encode(),
        }
        schema = schema.with_metadata(metadata)
        work = output / ".batches" / snapshot / scope / key
        for path in (output / "calibration.parquet", output / "test.parquet"):
            if path.is_file():
                previous = pq.read_schema(path).metadata or {}
                if any(previous.get(k) != v for k, v in metadata.items()):
                    raise ValueError("Choose a fresh output directory for this run and snapshot")
    results = {}
    for name in names:
        rows = list(score_split(detector, benchmark, name, work))
        table = pa.Table.from_pylist(rows, schema=schema)
        if output is not None:
            path = output / f"{name}.parquet"
            write_parquet(path, table)
            print(f"Wrote {len(rows):,} predictions to {path}", file=sys.stderr)
        else:
            results[name] = table
    return results
