"""Turn frozen documents into a restartable, local-only token cache."""

from __future__ import annotations

import multiprocessing
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..data import atomic_file, examples
from ..detector.decode import _windows
from ..fingerprints import comparison
from ..manifest import load_manifest, role_counts
from ..preprocessing import Preprocessor
from .crops import candidates, unique_crops
from .targets import Passage, prepare_document

SAMPLE = [("ids", pa.binary()), ("labels", pa.binary()), ("tallies", pa.binary())]
SCHEMA = pa.schema(
    [
        ("document_id", pa.string()),
        ("position", pa.int64()),
        ("original", pa.bool_()),
        (
            "passages",
            pa.list_(pa.struct([*SAMPLE, ("text", pa.string()), ("offsets", pa.binary())])),
        ),
        (
            "visits",
            pa.list_(
                pa.struct(
                    [
                        *SAMPLE,
                        ("epoch", pa.int32()),
                        ("length", pa.int32()),
                        ("cropped", pa.bool_()),
                    ]
                )
            ),
        ),
    ]
)


def pack(sample):
    ids, labels, tallies = sample
    return {
        "ids": ids.astype("<i4", copy=False).tobytes(),
        "labels": labels.astype("i1", copy=False).tobytes(),
        "tallies": tallies.astype("<i4", copy=False).tobytes(),
    }


def unpack(row):
    return (
        np.frombuffer(row["ids"], dtype="<i4"),
        np.frombuffer(row["labels"], dtype="i1"),
        np.frombuffer(row["tallies"], dtype="<i4").reshape(-1, 3),
    )


def tokenizer_at(location):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
    tokenizer.model_max_length = 10**9
    if not tokenizer.is_fast or tokenizer.pad_token_id is None:
        raise ValueError("Expected a fast tokenizer with padding and character offsets")
    return tokenizer


def _init(location):
    global _tokenizer, _processor
    _tokenizer = tokenizer_at(location)
    _processor = Preprocessor()


def _candidates(row):
    return candidates(row, _processor)


def jobs(rows, role, epochs, pool, reserved):
    """Choose views in stable row order, even with several preprocessing workers."""
    if role != "train":
        for row in rows:
            yield row, None, epochs
        return
    seen = {comparison(r["text"]) for r in rows}
    seen.update(reserved)
    for start in range(0, len(rows), 2048):
        chunk = rows[start : start + 2048]
        options = pool.map(_candidates, chunk, chunksize=16) if pool else map(_candidates, chunk)
        for row, choices in zip(chunk, options, strict=True):
            yield row, {"seed": row["crop_seed"], "crops": unique_crops(choices, seen)}, epochs


def _encode(job):
    row, plan, epochs = job
    parts, visits = prepare_document(row, plan, _tokenizer, _processor, epochs)
    info = {
        "document_id": row["document_id"],
        "position": row["position"],
        "original": row["origin"] == "original",
    }
    encoded = []
    for p in parts:
        d = pack((p.ids, p.labels, p.tallies))
        if plan is None:
            d.update(text=p.text, offsets=p.offsets.astype("<i4", copy=False).tobytes())
        encoded.append(d)
    info["passages"] = encoded
    info["visits"] = [
        dict(**pack(sample), epoch=e, length=width, cropped=crop)
        for e, width, crop, sample in visits
    ]
    return info


def small_sample(rows, per_class):
    """Stratify by original vs output and document verdict for a short pipeline check."""
    seen = Counter()
    chosen = []
    for row in rows:
        key = row["origin"], row["verdict"]
        if seen[key] < per_class:
            seen[key] += 1
            chosen.append(dict(row, position=len(chosen)))
        if len(chosen) == 4 * per_class:
            break
    if len(chosen) != 4 * per_class:
        raise ValueError("Missing document strata in smoke data")
    return chosen


def inputs(training, benchmark, train_cache, bench_cache, mode, extra=None, *, workers=1):
    subset = mode in ("smoke", "available")
    reserved = set()
    train = examples(training, "train", cache=train_cache, public_only=subset)
    dev = examples(
        benchmark, "dev", cache=bench_cache, roles={"selection", "calibration"}, public_only=subset
    )
    train = small_sample(train, 8) if mode == "smoke" else list(train)
    dev = list(dev)
    result = {"train": train}
    for role in ("selection", "calibration"):
        group = sorted((r for r in dev if r["role"] == role), key=lambda r: r["fit_order"])
        result[role] = (
            small_sample(group, 4 if role == "selection" else 8) if mode == "smoke" else group
        )
    if mode != "smoke":
        train_info = load_manifest(training, "anagram-training")
        bench_info = load_manifest(benchmark, "anagram-bench")
        for role, group in result.items():
            info = train_info if role == "train" else bench_info
            counts = len(group), sum(r["origin"] == "original" for r in group)
            if counts != role_counts(info, role, available_only=subset):
                raise ValueError(f"Unexpected {role} population. Run anagram verify.")
    if mode == "available":
        for index, row in enumerate(train):
            row["position"] = index
    if extra is not None:
        from .extend import add_generated

        reserved = add_generated(
            extra,
            training,
            benchmark,
            train,
            train_cache=train_cache,
            bench_cache=bench_cache,
            require_complete=not subset,
            workers=workers,
        )
    groups = set()
    for role, rows in result.items():
        current = {r["group_id"] for r in rows}
        if groups & current:
            raise ValueError(f"Source group shared with {role}")
        groups.update(current)
    return result, reserved


def prepare(
    out,
    location,
    training,
    benchmark,
    *,
    train_cache=None,
    bench_cache=None,
    workers=4,
    mode="full",
    epochs=2,
    extra=None,
):
    """The training path reads the two dev roles. It never uses test labels."""
    out.mkdir(exist_ok=True, parents=True)
    if all((out / f"{role}.parquet").is_file() for role in ("train", "selection", "calibration")):
        return
    data, reserved = inputs(
        training, benchmark, train_cache, bench_cache, mode, extra, workers=workers
    )
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init,
            initargs=(location,),
        )
    else:
        _init(location)
    try:
        for role, rows in data.items():
            file = out / f"{role}.parquet"
            if file.is_file():
                continue
            print(f"Preparing {len(rows):,} {role} documents", file=sys.stderr, flush=True)
            with (
                atomic_file(file) as tmp,
                pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer,
            ):
                inputs_iter = jobs(rows, role, epochs, pool, reserved)
                written = 0
                while chunk := list(islice(inputs_iter, 2048)):
                    result = pool.map(_encode, chunk, chunksize=16) if pool else map(_encode, chunk)
                    writer.write_table(
                        pa.Table.from_pylist(list(result), schema=SCHEMA), row_group_size=256
                    )
                    written += len(chunk)
                    if written % 8192 == 0 or written == len(rows):
                        print(f"{role}  {written:,}/{len(rows):,}", file=sys.stderr, flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def read_rows(path: Path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def load_passages(path: Path):
    result = []
    for row in read_rows(path):
        for p in row["passages"]:
            offsets = (
                None
                if p["offsets"] is None
                else np.frombuffer(p["offsets"], dtype="<i4").reshape(-1, 2)
            )
            result.append(
                Passage(row["document_id"], row["original"], *unpack(p), p["text"] or "", offsets)
            )
    if not result:
        raise ValueError("No supervised passages")
    return result


def token_stats(passages):
    counts = np.zeros(3, np.int64)
    ignored = 0
    windows = 0
    for p in passages:
        counts += np.bincount(p.labels[p.labels >= 0], minlength=3)
        ignored += int((p.labels < 0).sum())
        windows += len(_windows(len(p.ids), 512, 256))
    return {
        "documents": len({p.document_id for p in passages}),
        "passages": len(passages),
        "windows": windows,
        "supervised_tokens": counts.tolist(),
        "ignored_tokens": ignored,
    }


def crop_batches(path, epoch, seed, batch_size):
    """Shuffle document positions first. Use parent lengths for stable batching."""
    visits = {}
    n = 0
    for row in read_rows(path):
        index = row["position"]
        n = max(n, index + 1)
        for visit in row["visits"]:
            if visit["epoch"] == epoch:
                visits[index] = (
                    visit["length"],
                    unpack(visit),
                    visit["cropped"],
                    row["document_id"],
                )
    order = np.random.default_rng([seed, epoch]).permutation(n)
    for shard, start in enumerate(range(0, n, 512)):
        rows = sorted(
            (visits[i] for i in order[start : start + 512] if i in visits), key=lambda v: v[0]
        )
        batches = [rows[j : j + batch_size] for j in range(0, len(rows), batch_size)]
        np.random.default_rng([seed, epoch, shard]).shuffle(batches)
        yield from batches
