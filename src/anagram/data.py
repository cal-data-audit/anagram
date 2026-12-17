"""Read complete monthly Parquet shards in stable release order."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .manifest import MONTH, load_manifest
from .validation import document_body, validate_request


def batched(items, size):
    """Yield ordered batches, including a shorter final batch."""
    if size < 1:
        raise ValueError("Batch size must be positive")
    items = iter(items)
    while batch := tuple(islice(items, size)):
        yield batch


def shards(root: Path, table: str, split: str) -> list[Path]:
    """Use the revision's file list so a missing month cannot silently shrink a split."""
    if table not in ("data", "requests") or split not in ("train", "dev", "test"):
        raise ValueError("Unknown dataset table or split")
    root = Path(root)
    prefix = f"{table}/{split}-"
    paths = sorted((root / table).glob(f"{split}-*.parquet"))
    if not paths or any(not MONTH.fullmatch(p.stem[len(split) + 1 :]) for p in paths):
        raise FileNotFoundError(f"Missing or invalid {table} shards for {split} in {root}")
    if (root / "manifest.json").exists():
        dataset = "anagram-training" if split == "train" else "anagram-bench"
        info = load_manifest(root, dataset)
        expected = sorted(r["path"] for r in info["files"] if r["path"].startswith(prefix))
        if [p.relative_to(root).as_posix() for p in paths] != expected:
            raise ValueError(f"Missing or unexpected {table} shards for {split} in {root}")
        latest = paths[-1].stem[len(split) + 1 :]
        updated = table == "data" and split in {"train", "test"}
        if latest > info["version"] or (updated and latest != info["version"]):
            raise ValueError(f"Shard dates disagree with the manifest in {root}")
    return paths


def records(root, table, split, *, columns=None, batch_size=512):
    """Iterate in release order, including all months in the selected revision."""
    for path in shards(root, table, split):
        month = path.stem[len(split) + 1 :]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
            for row in batch.to_pylist():
                if columns is None and row["added_month"] != month:
                    raise ValueError(f"Incorrect added_month in {path}")
                yield row


def examples(root, split, *, roles=None, origins=None, table="data"):
    """Yield verified, ready-to-use documents or requests."""
    if (roles is not None or origins is not None) and table != "data":
        raise ValueError("Only documents have roles and origins")
    for row in records(root, table, split):
        if table == "requests":
            validate_request(row)
        else:
            if roles is not None and row["role"] not in roles:
                continue
            if origins is not None and row["origin"] not in origins:
                continue
            document_body(row)
        yield row


@contextmanager
def atomic_file(destination: Path):
    """Write beside the destination so the final rename stays on one filesystem."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.")
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_parquet(destination: Path, rows, schema=None):
    table = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows, schema=schema)
    with atomic_file(destination) as tmp:
        pq.write_table(table, tmp, compression="zstd", row_group_size=2048)


def write_json(destination: Path, obj):
    with atomic_file(destination) as tmp:
        tmp.write_text(
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
