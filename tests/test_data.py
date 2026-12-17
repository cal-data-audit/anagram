import hashlib

import pyarrow.parquet as pq
import pytest

from anagram.data import atomic_file, batched, examples, records, shards, write_json, write_parquet
from anagram.evaluation.report import Panel
from anagram.manifest import ROLES, load_manifest, role_counts, training_manifests
from anagram.validation import digest, validate_spans, validate_witnesses
from anagram.verify import Partition, verify_manifest


def test_batched_preserves_order_and_partial_batches():
    rows = iter(range(5))
    batches = batched(rows, 2)
    assert next(batches) == (0, 1)
    assert list(batches) == [(2, 3), (4,)]
    assert list(batched([], 2)) == []
    with pytest.raises(ValueError):
        list(batched(rows, 0))


def document(key, text, month="2026-11"):
    return dict(
        document_id=key, text=text, characters=len(text), sha256=digest(text), added_month=month
    )


def test_monthly_shards_keep_order_and_reject_missing_months(tmp_path):
    first = tmp_path / "data/train-2026-11.parquet"
    second = first.with_name("train-2027-01.parquet")
    write_parquet(first, [document("a", "Original text.")])
    frozen = first.read_bytes()
    assert [r["document_id"] for r in examples(tmp_path, "train")] == ["a"]
    write_parquet(second, [document("b", "Another writer.", "2027-01")])
    spec = dict(roles={"train": dict(original=1, output=1)}, requests=0)
    info = dict(
        dataset="anagram-training",
        version="2027-01",
        schema_version=2,
        splits={"train": spec},
        files=[dict(path="data/" + p.name) for p in [second, first]],
    )
    write_json(tmp_path / "manifest.json", info)
    assert first.read_bytes() == frozen
    assert [r["document_id"] for r in examples(tmp_path, "train")] == ["a", "b"]
    write_json(tmp_path / "manifest.json", dict(info, version="2027-02"))
    with pytest.raises(ValueError, match="Shard dates"):
        shards(tmp_path, "data", "train")
    write_json(tmp_path / "manifest.json", info)
    write_parquet(second, [document("b", "Another writer.")])
    with pytest.raises(ValueError, match="added_month"):
        list(records(tmp_path, "data", "train"))
    first.unlink()
    with pytest.raises(ValueError, match="Missing or unexpected"):
        shards(tmp_path, "data", "train")


def test_training_requires_the_same_revision_for_calibration(tmp_path):
    train, bench = tmp_path / "train", tmp_path / "bench"
    roles = {split: {k: dict(original=0, output=0) for k in keys} for split, keys in ROLES.items()}
    info = dict(version="2026-11", schema_version=2, files=[])
    write_json(
        train / "manifest.json",
        dict(
            info,
            dataset="anagram-training",
            splits={"train": dict(roles=roles["train"], requests=0)},
        ),
    )
    splits = {s: dict(roles=roles[s]) for s in ("dev", "test")}
    second = dict(info, dataset="anagram-bench", splits=splits)
    write_json(bench / "manifest.json", second)
    assert training_manifests(train, bench)[1] == second
    write_json(bench / "manifest.json", dict(second, version="2026-12"))
    with pytest.raises(ValueError, match="matching"):
        training_manifests(train, bench)


@pytest.mark.parametrize("value", [None, "", "Edited!"])
def test_incomplete_or_changed_text_fails(tmp_path, value):
    row = document("id", "Résumé.")
    row["text"] = value
    write_parquet(tmp_path / "data/test-2026-11.parquet", [row])
    with pytest.raises(ValueError, match="checksum"):
        list(examples(tmp_path, "test"))


def test_manifest_and_shard_integrity(tmp_path):
    name = "data/train-2026-11.parquet"
    f = tmp_path / name
    write_parquet(f, [{"a": 2}])
    record = dict(
        path=name,
        bytes=f.stat().st_size,
        sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        rows=pq.ParquetFile(f).metadata.num_rows,
    )
    split = dict(
        roles={"train": {"original": 0, "output": 1}},
        requests=1,
    )
    manifest = dict(
        dataset="anagram-training",
        version="2026-11",
        schema_version=2,
        splits={"train": split},
        files=[record],
    )
    write_json(tmp_path / "manifest.json", manifest)
    assert verify_manifest(tmp_path, "anagram-training") == manifest
    f.write_bytes(b"x" * record["bytes"])
    with pytest.raises(ValueError, match="SHA-256"):
        verify_manifest(tmp_path, "anagram-training")
    f.rename(f.with_name("train-2026-13.parquet"))
    with pytest.raises(ValueError, match="missing data files"):
        verify_manifest(tmp_path, "anagram-training")
    with pytest.raises(FileNotFoundError):
        shards(tmp_path, "data", "train")


def test_snapshot_membership_and_counts(tmp_path):
    dev = dict.fromkeys(("selection", "reporting", "development"), dict(original=0, output=0))
    dev["calibration"] = dict(original=2, output=1)
    splits = dict(
        dev=dict(roles=dev),
        test=dict(
            roles={"test": dict(original=1, output=1)},
        ),
    )
    manifest = dict(
        dataset="anagram-bench",
        version="2026-11",
        schema_version=2,
        splits=splits,
        files=[dict(path="data/test-2026-11.parquet")],
    )
    path = tmp_path / "manifest.json"
    write_json(path, manifest)
    info = load_manifest(tmp_path, "anagram-bench")
    assert role_counts(info, "calibration") == (3, 2)
    doc = dict(role="test", task="essay", seen_task=False)
    write_parquet(
        tmp_path / "data/test-2026-11.parquet",
        [
            dict(doc, document_id="a", verdict="Human", origin="original", generator=None),
            dict(doc, document_id="b", verdict="AI", origin="output", generator="writer"),
        ],
    )
    assert Panel.load(tmp_path, "test").ids == ["a", "b"]
    splits["test"]["roles"]["test"]["original"] = 2
    write_json(path, manifest)
    with pytest.raises(ValueError, match="test membership"):
        Panel.load(tmp_path, "test")
    write_json(path, dict(manifest, schema_version=99))
    with pytest.raises(ValueError, match="manifest format"):
        load_manifest(tmp_path, "anagram-bench")
    for value in (-1, True, "1", 1.5):
        splits["test"]["roles"]["test"]["original"] = value
        write_json(path, manifest)
        with pytest.raises(ValueError, match="test counts"):
            load_manifest(tmp_path, "anagram-bench")


def test_failed_atomic_write_preserves_previous_file(tmp_path):
    path = tmp_path / "data"
    path.write_text("good")
    with pytest.raises(RuntimeError), atomic_file(path) as file:
        file.write_text("incomplete")
        raise RuntimeError
    assert path.read_text() == "good"


def test_spans_and_evidence_are_total_and_bounded():
    row = dict(
        document_id="x",
        origin="output",
        characters=3,
        ai_share=0.5,
        verdict="Mixed",
        spans=[dict(start=0, end=3, label="AA")],
    )
    validate_spans(row)
    with pytest.raises(ValueError):
        validate_spans(dict(row, characters=4))
    with pytest.raises(ValueError):
        validate_spans(dict(row, ai_share=1))
    linked = [[dict(part=0, start=0, end=4)]]
    validate_witnesses(["H"], linked, [4])
    for labels, links in [(["H"], [[]]), (["AG"], linked), (["AA"], [])]:
        with pytest.raises(ValueError):
            validate_witnesses(labels, links, [4])
    with pytest.raises(ValueError):
        validate_witnesses(["H"], linked, [3])


@pytest.mark.parametrize(
    "kind",
    ["groups", "records", "ids", "hashes", "fingerprints"],
)
def test_split_overlap_is_rejected(kind):
    first, second = Partition(), Partition()
    getattr(first, kind).add("key")
    first.separate(second)
    getattr(second, kind).add("key")
    with pytest.raises(ValueError, match=kind):
        first.separate(second)
