"""Validate newly generated writing against the splits before adding it to training."""

from __future__ import annotations

import hashlib
import sys

import pyarrow.parquet as pq

from ..data import records
from ..fingerprints import identities, identity_keys, workers_for_checks
from ..generation.run import SCHEMA, labeled_document
from ..sources.restore import document_body, read_cache
from ..validation import check, validate_spans


def _existing_texts(root, split, cache, documents, groups, require_complete):
    """Check source groups and exact hashes even for text that cannot be restored."""
    values = read_cache(root, cache)
    cols = ["document_id", "group_id", "sha256", "text", "template", "references", "characters"]
    missing = 0
    for row in records(root, "data", split, columns=cols):
        if split != "train":
            check(row["group_id"] not in groups, "Extension contains a held-out group")
        check(row["sha256"] not in documents, "Duplicate text in training extension")
        if not set(row["references"]) <= values.keys():
            if require_complete:
                raise ValueError("Restore all document text for full extension duplicate checks")
            missing += 1
            continue
        yield document_body(row, values)
    if missing:
        print(
            f"{split}  checked only groups and exact hashes for {missing:,} unavailable texts",
            file=sys.stderr,
        )


def add_generated(
    extra,
    training,
    benchmark,
    train,
    *,
    train_cache=None,
    bench_cache=None,
    require_complete=False,
    workers=1,
):
    """Reject held-out groups and duplicate passages without consulting test labels."""
    table = pq.read_table(extra)
    check(table.schema.equals(SCHEMA), "Pass generated.parquet from anagram generate")
    check(len(table) > 0, "No new training examples in the supplied file")
    check(set(table["split"].to_pylist()) == {"train"}, "Only train outputs can extend training")
    requested = set(table["request_id"].to_pylist())
    columns = ["request_id", "split", "task", "source_id", "group_id", "domain"]
    requests = {
        r["request_id"]: r
        for r in records(training, "requests", "train", columns=columns)
        if r["request_id"] in requested and r["split"] == "train"
    }
    check(requested == requests.keys(), "Extension contains a request outside the training split")

    rows = table.to_pylist()
    new_keys = set()
    groups = set()
    documents = set()
    for row in rows:
        req = requests[row["request_id"]]
        validate_spans(row)
        text = document_body(row, {})
        model = {"id": row["generator"], "effort": row["effort"]}
        check(
            row == labeled_document(req, model, text, row["spans"]),
            "Inconsistent extension metadata",
        )
        keys = identity_keys(text)
        check(keys.isdisjoint(new_keys), "Duplicate text or passage in training extension")
        new_keys.update(keys)
        groups.add(row["group_id"])
        documents.add(row["sha256"])

    reserved = set()
    with workers_for_checks(workers) as pool:
        for root, split, cache in (
            (benchmark, "test", bench_cache),
            (benchmark, "dev", bench_cache),
            (training, "train", train_cache),
        ):
            texts = _existing_texts(root, split, cache, documents, groups, require_complete)
            for key in identities(texts, pool):
                check(key not in new_keys, f"Duplicate text or passage from {split}")
                if key[0] == "comparison":
                    reserved.add(key[1])
    position = max(r["position"] for r in train) + 1
    for i, row in enumerate(rows, position):
        key = row["document_id"]
        seed = hashlib.blake2b(key.encode(), digest_size=8, person=b"crop-visit").hexdigest()
        row.update(position=i, role="train", crop_seed=seed)
        train.append(row)
    return reserved
