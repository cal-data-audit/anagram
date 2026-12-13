"""Read Anagram's sorted Parquet shards. Missing text is never dropped implicitly."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from .manifest import table_dir
from .sources.restore import document_body, materialize_request, read_cache


def shards(root: Path, table: str, split: str) -> list[Path]:
    paths = sorted(table_dir(root, table).glob(f"{split}-*-of-*.parquet"))
    expected = [f"{split}-{i:05}-of-{len(paths):05}.parquet" for i in range(len(paths))]
    if not paths or [p.name for p in paths] != expected:
        raise FileNotFoundError(f"Missing or incomplete {table} shards for {split} in {root}")
    return paths


def records(root, table, split, *, columns=None, batch_size=512):
    """Iterate in release order, even when there are multiple shards."""
    for path in shards(Path(root), table, split):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def require_fields(rows: Iterable[dict], values: dict):
    wanted = set()
    for row in rows:
        wanted.update(row["references"])
    missing = wanted - values.keys()
    if missing:
        raise ValueError(
            f"Missing {len(missing):,} publisher fields. Run anagram restore and pass its cache. "
            "See sources/restoration/files.csv in the dataset."
        )


def examples(root, split, *, cache=None, roles=None, origins=None, public_only=False, table="data"):
    """Yield verified, ready-to-use documents or requests. Pass public_only=True for a subset."""
    if table not in ("data", "requests"):
        raise ValueError("Expected data or requests")
    filters = {
        k: set(values) for k, values in (("role", roles), ("origin", origins)) if values is not None
    }
    if filters and table != "data":
        raise ValueError("Only documents have roles and origins")

    def selected(row):
        return all(row[key] in choices for key, choices in filters.items())

    directory = Path(root)
    values = {} if public_only else read_cache(directory, Path(cache) if cache else None)
    if not public_only:
        cols = ["references", *filters]
        require_fields(
            (r for r in records(directory, table, split, columns=cols) if selected(r)),
            values,
        )
    for r in records(directory, table, split):
        if not selected(r) or (public_only and r["references"]):
            continue
        if table == "data":
            r["text"] = document_body(r, values)
            yield r
        else:
            yield materialize_request(r, values)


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
