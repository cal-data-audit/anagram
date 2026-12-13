"""Validate the public release with or without access to the publisher archives."""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

from .data import records
from .fingerprints import identities, workers_for_checks
from .manifest import load_manifest
from .sources.cache import sources
from .sources.readers import digest
from .sources.restore import document_body, materialize_request, read_cache, references
from .validation import check, validate_spans

TABLES = ("data", "sources", "requests")


def verify_manifest(root, name):
    manifest = load_manifest(root, name)
    files = {
        p.relative_to(root).as_posix(): p
        for table in TABLES
        for p in (root / table).rglob("*")
        if p.is_file() and not p.name.startswith(".")
    }
    registered = {r["path"]: r for r in manifest["files"]}
    check(
        len(registered) == len(manifest["files"]) and registered.keys() == files.keys(),
        f"Unexpected or missing data files in {root}",
    )
    for key, f in files.items():
        meta = registered[key]
        check(f.stat().st_size == meta["bytes"], f"File size mismatch for {f}")
        with f.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        check(actual == meta["sha256"], f"SHA-256 mismatch for {f}")
        if f.suffix == ".parquet":
            check(
                pq.ParquetFile(f).metadata.num_rows == meta["rows"], f"Row count mismatch for {f}"
            )
        elif f.suffix == ".csv":
            with f.open(encoding="utf-8", newline="") as stream:
                check(
                    sum(1 for _ in csv.DictReader(stream)) == meta["rows"],
                    f"Row count mismatch for {f}",
                )
    return manifest


@dataclass
class Partition:
    ids: set = field(default_factory=set)
    groups: set = field(default_factory=set)
    records: set = field(default_factory=set)
    hashes: set = field(default_factory=set)
    fingerprints: set = field(default_factory=set)
    tasks: dict = field(default_factory=dict)

    def separate(self, other):
        for key in ("ids", "groups", "records", "hashes", "fingerprints"):
            check(
                getattr(self, key).isdisjoint(getattr(other, key)), f"Cross-split overlap in {key}"
            )
        for task in self.tasks.keys() & other.tasks.keys():
            check(self.tasks[task] == other.tasks[task], f"Inconsistent task membership for {task}")


def catalogue(root):
    with (root / "sources/catalog.csv").open(encoding="utf-8", newline="") as stream:
        names = {row["source_id"] for row in csv.DictReader(stream)}
    lookup = {}
    for r in pq.read_table(root / "sources/records.parquet").to_pylist():
        key = r["record_key"]
        check(key not in lookup and r["source_id"] in names, f"Invalid source credit for {key}")
        if r["record_id"] is not None:
            check(digest(r["record_id"]) == r["record_sha256"], f"Invalid source key for {key}")
        lookup[key] = r["source_id"]
    return lookup


def check_requests(root, spec, values, locators, credits, partition, used):
    ids = set()
    public = ready = 0
    for r in records(root, "requests", "train"):
        k = r["request_id"]
        check(k not in ids and r["split"] == "train", f"Invalid request {k}")
        ids.add(k)
        refs = set(r["references"])
        used.update(refs)
        parts = [*r["stages"], r["prefix"], r["suffix"], r["mirror"], *r["evidence"]]
        check(
            {field for text in parts for field in references(text)} == refs
            and refs <= locators.keys(),
            f"Incorrect fields for request {k}",
        )
        check(credits.get(r["source_record"]) == r["source_id"], f"Missing source credit for {k}")
        check(
            len(r["evidence"]) == len(r["evidence_records"]),
            f"Invalid evidence count for {k}",
        )
        check(set(r["evidence_records"]) <= credits.keys(), f"Missing evidence credit for {k}")
        public += not refs
        if refs <= values.keys():
            req = materialize_request(r, values)
            for i, stage in enumerate(req["stages"]):
                check(
                    stage.count("[[anagram:parent]]") == int(i > 0),
                    f"Invalid parent reference for {k}",
                )
            ready += 1
        partition.groups.add(r["group_id"])
        partition.records.update([r["source_record"], *r["evidence_records"]])
    check(
        len(ids) == spec["requests"] and public == spec["included_requests"],
        "Incorrect training request counts",
    )
    return {"requests": len(ids), "verified_requests": ready}


def verify_split(root, split, spec, values, locators, credits, used, pool, deep):
    part = Partition()
    totals = Counter()
    included = Counter()
    fit = set()
    last = -1
    ready = 0
    texts = []
    for row in records(root, "data", split):
        k = row["document_id"]
        check(k and k not in part.ids and row["split"] == split, f"Invalid {split} ID {k}")
        part.ids.add(k)
        part.groups.add(row["group_id"])
        part.hashes.add(row["sha256"])
        role, origin = row["role"], row["origin"]
        check(role in spec["roles"] and origin in ("original", "output"), f"Invalid role in {k}")
        totals[role, origin] += 1
        check(row["position"] > last, f"Invalid row order for {k}")
        last = row["position"]
        if split == "train":
            seed = row["crop_seed"]
            check(
                isinstance(seed, str)
                and len(seed) == 16
                and all(c in "0123456789abcdef" for c in seed),
                f"Invalid crop seed for {k}",
            )
        elif role in ("selection", "calibration"):
            order = row["fit_order"]
            check(type(order) is int and order not in fit, f"Invalid fit order for {k}")
            fit.add(order)
        else:
            check(row["fit_order"] is None, f"Unexpected fit membership in {k}")
        validate_spans(row)
        keys = row["source_records"]
        check(
            keys and credits.get(keys[0]) == row["source_id"] and set(keys) <= credits.keys(),
            f"Missing source credit for {k}",
        )
        part.records.update(keys)
        if origin == "output":
            task = row["task"]
            seen = split == "train" or row["seen_task"]
            check(
                task
                and row["generator"]
                and type(seen) is bool
                and part.tasks.setdefault(task, seen) == seen,
                f"Inconsistent task or generator metadata for {k}",
            )
        else:
            check(row["generator"] is None and len(keys) == 1, f"Invalid original in {k}")
        refs = set(row["references"])
        check(
            refs <= locators.keys() and references(row["template"] or "") == refs,
            f"Undeclared source field in {k}",
        )
        check(
            (row["text"] is None) == bool(refs) and (row["template"] is None) == (not refs),
            f"Inconsistent document representation in {k}",
        )
        used.update(refs)
        included[role, origin] += not refs
        if refs <= values.keys():
            body = document_body(row, values)
            ready += 1
            if deep:
                texts.append(body)
                if len(texts) == 2048:
                    part.fingerprints.update(identities(texts, pool))
                    texts.clear()
    if texts:
        part.fingerprints.update(identities(texts, pool))
    for key, counts in (("roles", totals), ("included", included)):
        for role, expected in spec[key].items():
            check(
                all(counts[role, kind] == n for kind, n in expected.items()),
                f"Invalid {role} {key} counts",
            )
    report = {"documents": len(part.ids), "verified_texts": ready, "tasks": len(part.tasks)}
    if split == "train":
        report.update(check_requests(root, spec, values, locators, credits, part, used))
    report["groups"] = len(part.groups)
    if deep:
        report["preprocessed"] = ready
    return part, report


def verify(
    training=None,
    benchmark=None,
    *,
    cache=None,
    deep=False,
    near_duplicates=False,
    require_complete=False,
    workers=4,
):
    """Validate accessible fields. Word overlap requires all document fields."""
    if near_duplicates:
        if not benchmark:
            raise ValueError("Use --benchmark to compare two or more splits")
        from .overlap import check_near_duplicates

    if not (training or benchmark) or workers < 1:
        raise ValueError("Choose at least one dataset and a positive worker count")
    spec = [
        (training, "anagram-training", ["train"]),
        (benchmark, "anagram-bench", ["dev", "test"]),
    ]
    result = {"datasets": {}, "splits": {}, "disjoint_pairs": []}
    partitions = {}
    manager = workers_for_checks(workers) if deep else nullcontext()
    with manager as pool:
        for directory, name, splits in spec:
            if directory is None:
                continue
            root = Path(directory)
            manifest = verify_manifest(root, name)
            _, locators = sources([root])
            credits = catalogue(root)
            values = read_cache(root, Path(cache) if cache else None)
            missing = len(locators) - len(values)
            if require_complete and missing:
                raise ValueError(
                    f"Missing {missing:,} publisher fields for {name}. Run anagram restore first."
                )
            result["datasets"][name] = {
                "verified_files": len(manifest["files"]),
                "missing_fields": missing,
            }
            used = set()
            for split in splits:
                print(f"Checking {split}", file=sys.stderr, flush=True)
                part, report = verify_split(
                    root,
                    split,
                    manifest["splits"][split],
                    values,
                    locators,
                    credits,
                    used,
                    pool,
                    deep,
                )
                result["splits"][split] = report
                for earlier, other in partitions.items():
                    part.separate(other)
                    result["disjoint_pairs"].append([earlier, split])
                partitions[split] = part
            check(used == locators.keys(), f"Unreferenced source fields in {name}")
            referenced = set().union(*(partitions[s].records for s in splits))
            check(referenced == credits.keys(), f"Unreferenced source records in {name}")
    if near_duplicates:
        if any(s["verified_texts"] != s["documents"] for s in result["splits"].values()):
            raise ValueError("Restore all document fields before checking for near duplicates")
        print("Checking cross-split word overlap", file=sys.stderr, flush=True)
        result["near_duplicates"] = check_near_duplicates(training, benchmark, cache)
    return result
