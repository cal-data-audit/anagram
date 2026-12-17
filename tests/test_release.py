"""Local integration checks for the prepared datasets, when present."""

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from anagram.data import records, write_parquet
from anagram.generation.run import SCHEMA, labeled_document, run
from anagram.manifest import manifest_hash
from anagram.training.extend import add_generated
from anagram.verify import verify

ROOT = Path(__file__).resolve().parents[1]
T = ROOT.parent / "anagram-training"
A = ROOT.parent / "anagram-bench"
training = pytest.mark.skipif(not (T / "manifest.json").exists(), reason="Training data absent")
benchmark = pytest.mark.skipif(not (A / "manifest.json").exists(), reason="Benchmark data absent")


@training
@benchmark
def test_public_files_and_disjoint_partitions():
    report = verify(T, A)
    assert len(report["disjoint_pairs"]) == 3
    for split in ("train", "dev", "test"):
        counts = report["splits"][split]
        assert 0 < counts["verified_texts"] == counts["documents"]
    train = report["splits"]["train"]
    assert 0 < train["verified_requests"] == train["requests"]


@benchmark
def test_offline_benchmark_generation(tmp_path):
    result = run(
        ROOT / "examples/benchmark.yaml",
        A,
        tmp_path,
        split="dev",
        responses=ROOT / "examples/benchmark.jsonl",
    )
    assert result["calls"] == 0 and result["retained"] == 1
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["manifest_sha256"] == manifest_hash(A)
    (doc,) = pq.read_table(tmp_path / "generated.parquet").to_pylist()
    assert doc["split"] == "dev" and doc["verdict"] == "AI"


@training
def test_offline_training_generation(tmp_path):
    result = run(
        ROOT / "examples/training.yaml", T, tmp_path, responses=ROOT / "examples/training.jsonl"
    )
    assert result["calls"] == 0 and result["retained"] == 1
    (row,) = pq.read_table(tmp_path / "generated.parquet").to_pylist()
    assert row["split"] == "train" and row["verdict"] == "AI" and row["spans"]


@training
@benchmark
def test_extension_rejects_test_content(tmp_path):
    request = next(records(T, "requests", "train"))
    text = next(records(A, "data", "test", columns=["text"]))["text"]
    doc = labeled_document(
        request,
        dict(id="local", effort="standard"),
        text,
        [dict(start=0, end=len(text), label="AG")],
    )
    file = tmp_path / "generated.parquet"
    write_parquet(file, [doc], SCHEMA)
    with pytest.raises(ValueError, match="Duplicate text"):
        add_generated(file, T, A, [dict(position=0)])
    for split in ("dev", "test"):
        write_parquet(file, [dict(doc, split=split)], SCHEMA)
        with pytest.raises(ValueError, match="Only train outputs"):
            add_generated(file, T, A, [dict(position=0)])
