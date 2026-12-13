"""Build a verified cache from local publisher files or explicit HTTPS downloads."""

from __future__ import annotations

import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

from ..data import write_parquet
from ..manifest import table_dir
from .readers import digest, indexed_reviews
from .restore import _files, extract


def sources(directories):
    files = {}
    records = {}
    for directory in directories:
        for item in _files(directory):
            key = (item["source_id"], item["file"])
            if Path(key[1]).name != key[1] or key[1] in ("", ".", ".."):
                raise ValueError("Invalid publisher filename")
            if files.setdefault(key, item) != item:
                raise ValueError("Inconsistent publisher file metadata")
        for r in pq.read_table(table_dir(directory, "restoration") / "fields.parquet").to_pylist():
            if (r["source_id"], r["file"]) not in files or records.setdefault(r["ref"], r) != r:
                raise ValueError("Inconsistent source locator")
    return files, records


def download(info, folder):
    """Stream one pinned archive into scratch space. Check its digest when supplied."""
    import requests

    url = info["url"]
    if urlparse(url).scheme != "https":
        raise ValueError("Publisher downloads require an HTTPS URL")
    path = folder / info["file"]
    h = hashlib.sha256()
    with requests.get(
        url, stream=True, timeout=(30, 180), headers={"Accept-Encoding": "identity"}
    ) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise ValueError(
                f"{path.name} needs manual publisher access. Put the file in the raw directory."
            )
        with path.open("xb") as f:
            for data in response.iter_content(4 * 1024 * 1024):
                f.write(data)
                h.update(data)
    if info["archive_sha256"] and h.hexdigest() != info["archive_sha256"]:
        raise ValueError(f"Archive checksum mismatch for {path.name}")
    return path


def available(raw, source, name):
    if (raw / name).is_file():
        return True
    for key, table in [
        ("food_com_recipes", "RAW_recipes.csv"),
        ("food_com_reviews", "RAW_interactions.csv"),
    ]:
        if source == key:
            return any((raw / variant).is_file() for variant in (table, table + ".zip"))
    return False


def restore(
    directories,
    raw,
    cache,
    *,
    selected=None,
    fetch=False,
    require_complete=False,
    review_index=None,
    documents_only=False,
):
    """Extract each file once, including when training and evaluation use the same archive."""
    if any(cache.resolve().is_relative_to(d.resolve()) for d in directories):
        raise ValueError("Keep the local text cache outside the dataset directories")
    files, records = sources(directories)
    if documents_only:
        required = set()
        for directory in directories:
            for path in sorted((directory / "data").glob("*.parquet")):
                for batch in pq.ParquetFile(path).iter_batches(columns=["references"]):
                    required.update(k for row in batch.column(0).to_pylist() for k in row)
        if not required <= records.keys():
            raise ValueError("Missing document field definitions")
        records = {k: records[k] for k in required}
    source_ids = {s for s, _ in files}
    selected = set(selected) if selected else source_ids
    if selected - source_ids:
        raise ValueError(f"Unknown source(s) {sorted(selected - source_ids)}")
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = cache / "fields.parquet"
    values = {}
    if output.exists():
        for r in pq.read_table(output).to_pylist():
            k = r["ref"]
            if k in records and digest(r["text"]) != records[k]["sha256"]:
                raise ValueError(f"Cache checksum mismatch for {k}")
            values[k] = r["text"]
    if review_index is not None:
        wanted = (r for k, r in records.items() if k not in values and r["source_id"] in selected)
        values.update(indexed_reviews(review_index, wanted))
    pending = defaultdict(lambda: defaultdict(list))
    for k, r in records.items():
        if k not in values and r["source_id"] in selected:
            pending[r["file"]][r["source_id"]].append(r)

    def save():
        rows = [{"ref": k, "text": v} for k, v in sorted(values.items())]
        write_parquet(output, rows, pa.schema([("ref", pa.string()), ("text", pa.string())]))

    for i, (name, groups) in enumerate(sorted(pending.items()), 1):
        found = all(available(raw, source, name) for source in groups)
        if not found and not fetch and not any(available(raw, s, name) for s in groups):
            continue
        with TemporaryDirectory(dir=cache) as temp:
            local = raw / name
            if fetch and not found:
                print(f"Downloading {name}", file=sys.stderr, flush=True)
                local = download(files[next(iter(groups)), name], Path(temp))
            for source, locators in groups.items():
                if not available(local.parent, source, name):
                    continue
                values.update(extract(local, source, locators))
                print(f"{name}  {len(locators):,} verified fields", file=sys.stderr, flush=True)
            # Preserve completed large archives across restarts.
            if i % 16 == 0 or name.endswith((".gz", ".jsonl", ".zip")):
                save()
    save()
    missing = Counter(r["source_id"] for k, r in records.items() if k not in values)
    if require_complete and missing:
        raise ValueError(f"Publisher fields still required {dict(missing)}")
    return {
        "ready_fields": len(records) - sum(missing.values()),
        "total_fields": len(records),
        "missing_by_source": dict(sorted(missing.items())),
    }
