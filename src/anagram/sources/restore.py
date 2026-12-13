"""Restore publisher-backed inputs without changing any benchmark memberships."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from ..manifest import table_dir
from .readers import digest, fields
from .render import document_text

REFERENCE = re.compile(r"\{\{(r_[a-f0-9]{24}):(\d+):(\d+)(:render)?\}\}")
SOURCE = re.compile(r"\[\[anagram:source:(\d+)\]\]")


def references(text: str) -> set[str]:
    return {match[1] for match in REFERENCE.finditer(text)}


def expand(template: str, values: dict[str, str]) -> str:
    """Resolve half-open Python character intervals on verified publisher fields."""

    def value(m):
        field = values[m[1]]
        a, b = int(m[2]), int(m[3])
        if not (0 <= a <= b <= len(field)):
            raise ValueError(f"Invalid source interval for {m[1]}")
        body = field[a:b]
        return document_text("rendered_prose", body) if m[4] else body

    return REFERENCE.sub(value, template)


def request_digest(r: dict) -> str:
    fields = [r["stages"], r["prefix"], r["suffix"], r["evidence"], r["mirror"]]
    return digest(json.dumps(fields, ensure_ascii=False, separators=(",", ":")))


def materialize_request(row: dict, values: dict[str, str]) -> dict:
    """Insert source parts into the prompt before resolving publisher fields."""

    def part(match):
        index = int(match[1])
        if index >= len(row["evidence"]):
            raise ValueError(f"Unknown source part in {row['request_id']}")
        return row["evidence"][index]

    def render(template):
        return expand(SOURCE.sub(part, template), values)

    data = dict(row)
    for field in ("prefix", "suffix", "mirror"):
        data[field] = render(row[field])
    data["stages"] = [render(s) for s in row["stages"]]
    data["evidence"] = [expand(s, values) for s in row["evidence"]]
    if request_digest(data) != row["sha256"]:
        raise ValueError(f"Request checksum mismatch for {row['request_id']}")
    return data


def document_body(row: dict, values: dict[str, str]) -> str:
    body = row["text"]
    if body is None:
        body = expand(row["template"], values)
    if len(body) != row["characters"] or digest(body) != row["sha256"]:
        raise ValueError(f"Document checksum mismatch for {row['document_id']}")
    return body


def _files(directory: Path):
    with (table_dir(directory, "restoration") / "files.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def restore_fields(
    directory: Path,
    raw: Path,
    wanted: Iterable[str] | None = None,
    sources: Iterable[str] | None = None,
) -> dict[str, str]:
    """Read available sources. A local publisher archive never needs to be unpacked."""
    import pyarrow.parquet as pq

    keys = None if wanted is None else set(wanted)
    selected = None if sources is None else set(sources)
    locators = pq.read_table(table_dir(directory, "restoration") / "fields.parquet").to_pylist()
    groups = defaultdict(list)
    for r in locators:
        if keys is not None and r["ref"] not in keys:
            continue
        if selected is not None and r["source_id"] not in selected:
            continue
        name = r["file"]
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid publisher filename")
        groups[r["source_id"], name].append(r)

    values = {}
    for (source, name), records in sorted(groups.items()):
        path = raw / name
        if not path.is_file():
            if source not in ("food_com_recipes", "food_com_reviews"):
                continue
            csv_name = "RAW_recipes.csv" if source == "food_com_recipes" else "RAW_interactions.csv"
            if not any((raw / p).is_file() for p in (csv_name, csv_name + ".zip")):
                continue
        values.update(extract(path, source, records))
    return values


def read_cache(directory: Path, cache: Path | None) -> dict[str, str]:
    """Only trust restored text whose hash agrees with this release."""
    if cache is None:
        return {}
    import pyarrow.parquet as pq

    path = cache / "fields.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run anagram restore first.")
    expected = {
        r["ref"]: r["sha256"]
        for r in pq.read_table(
            table_dir(directory, "restoration") / "fields.parquet", columns=["ref", "sha256"]
        ).to_pylist()
    }
    verified = {}
    for r in pq.read_table(path).to_pylist():
        if r["ref"] not in expected:
            continue
        if digest(r["text"]) != expected[r["ref"]]:
            raise ValueError(f"Restored text failed verification for {r['ref']}")
        verified[r["ref"]] = r["text"]
    return verified


def extract(path, source, records):
    values = {}
    name = path.name
    index = {(r["record_sha256"], r["field"]): r for r in records}
    for key, field, value in fields(path, source, records):
        r = index.get((key, field))
        if r is None:
            continue
        if not isinstance(value, str) or digest(value) != r["sha256"]:
            raise ValueError(f"Unexpected edition for {name}, field {r['ref']}")
        values[r["ref"]] = value
    missing = {r["ref"] for r in records} - values.keys()
    if missing:
        raise ValueError(f"{name} is missing {len(missing)} expected fields. Check the edition.")
    return values
