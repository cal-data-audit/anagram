import csv
import gzip
import hashlib
import json

import pyarrow.parquet as pq
import pytest

from anagram.data import atomic_file, examples, records, shards, write_json, write_parquet
from anagram.evaluation.report import Panel
from anagram.manifest import load_manifest, role_counts
from anagram.sources.cache import restore
from anagram.sources.readers import digest
from anagram.sources.restore import (
    document_body,
    expand,
    materialize_request,
    read_cache,
    references,
    request_digest,
)
from anagram.validation import validate_spans, validate_witnesses
from anagram.verify import Partition, verify_manifest

REF = "r_" + "0" * 24
SOURCE = "google_local_2021"
NAME = "review-State.json.gz"
HUMAN = "Fine café today."


def dataset(tmp_path):
    root = tmp_path / "data-repo"
    raw = tmp_path / "raw"
    raw.mkdir()
    look = root / "sources/restoration"
    look.mkdir(parents=True)
    with (look / "files.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["source_id", "file", "url", "bytes", "archive_sha256"],
                [SOURCE, NAME, "https://example.org/data", "", ""],
            ]
        )
    write_parquet(
        look / "fields.parquet",
        [
            dict(
                ref=REF,
                source_id=SOURCE,
                file=NAME,
                line=2,
                field="body",
                record_sha256=digest("a"),
                sha256=digest(HUMAN),
            )
        ],
    )
    docs = [
        dict(
            document_id="a",
            text="Hello",
            characters=5,
            role="train",
            references=[],
            template=None,
            sha256=digest("Hello"),
        ),
        dict(
            document_id="b",
            text=None,
            characters=len(HUMAN),
            role="train",
            references=[REF],
            template="{{" + REF + ":0:16}}",
            sha256=digest(HUMAN),
        ),
    ]
    write_parquet(root / "data/train-00000-of-00001.parquet", docs)
    return root, raw, tmp_path / "out"


def test_local_restore_is_resumable_and_verified(tmp_path):
    root, raw, cache = dataset(tmp_path)
    partial = restore([root], raw, cache)
    assert partial["missing_by_source"] == {SOURCE: 1}
    assert [r["document_id"] for r in examples(root, "train", public_only=True)] == ["a"]
    with pytest.raises(ValueError, match="publisher"):
        next(examples(root, "train", cache=cache))
    with pytest.raises(ValueError, match="still required"):
        restore([root], raw, cache, require_complete=True)
    with gzip.open(raw / NAME, "wt", encoding="utf-8") as f:
        f.write("{}\n" + json.dumps({"text": HUMAN}) + "\n")
    assert restore([root], raw, cache, require_complete=True)["ready_fields"] == 1
    (raw / NAME).unlink()
    assert restore([root], raw, cache)["ready_fields"] == 1
    assert [r["text"] for r in examples(root, "train", cache=cache)] == ["Hello", HUMAN]
    assert next(records(root, "data", "train", columns=["document_id"])) == {"document_id": "a"}
    write_parquet(cache / "fields.parquet", [dict(ref=REF, text="different")])
    with pytest.raises(ValueError, match="verification"):
        read_cache(root, cache)


def test_review_index_equivalence_and_wrong_edition(tmp_path):
    root, raw, cache = dataset(tmp_path)
    index = tmp_path / "index.parquet"
    write_parquet(index, [dict(file=NAME, line=2, body="Another version.")])
    with pytest.raises(ValueError, match="checksum"):
        restore([root], raw, cache, review_index=index)
    write_parquet(index, [dict(file=NAME, line=2, body=HUMAN)])
    restore([root], raw, cache, review_index=index, documents_only=True, require_complete=True)
    assert read_cache(root, cache) == {REF: HUMAN}
    with pytest.raises(ValueError, match="outside"):
        restore([root], raw, root / "secrets")
    with pytest.raises(ValueError, match="Unknown"):
        restore([root], raw, cache, selected=["unknown"])


def test_download_mock_validates_archive_hash(tmp_path, monkeypatch):
    from anagram.sources.cache import download

    class Download:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, _):
            yield b"abc"

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: Download())
    info = {"url": "https://example.org/archive", "file": "archive", "archive_sha256": "bad"}
    with pytest.raises(ValueError, match="checksum"):
        download(info, tmp_path)
    info["file"] = "other"
    info["archive_sha256"] = hashlib.sha256(b"abc").hexdigest()
    assert download(info, tmp_path).read_bytes() == b"abc"
    with pytest.raises(ValueError, match="HTTPS"):
        download(dict(info, url="file:///local"), tmp_path)


def test_reference_intervals_use_unicode_codepoints():
    text = "👋 café"
    source = {REF: text}
    token = "{{" + REF + ":2:6}}"
    assert references(token) == {REF}
    assert expand("**" + token + "**", source) == "**café**"
    with pytest.raises(ValueError, match="interval"):
        expand("{{" + REF + ":2:7}}", source)
    r = dict(stages=["Hello"], prefix="", suffix="", evidence=["café"], mirror="", request_id="p")
    r["sha256"] = request_digest(r)
    assert materialize_request(dict(r, evidence=[token]), source) == r
    prompt = dict(r, stages=["Read café", "Review [[anagram:parent]]"], prefix="café")
    prompt["sha256"] = request_digest(prompt)
    part = "[[anagram:source:0]]"
    template = dict(
        prompt, stages=["Read " + part, prompt["stages"][1]], prefix=part, evidence=[token]
    )
    assert materialize_request(template, source) == prompt
    with pytest.raises(ValueError, match="source part"):
        materialize_request(dict(template, prefix="[[anagram:source:1]]"), source)
    with pytest.raises(ValueError, match="checksum"):
        materialize_request(dict(r, mirror="unexpected"), source)
    with pytest.raises(ValueError, match="checksum"):
        document_body(dict(text=text, sha256=digest(text), characters=7, document_id="x"), {})


def test_manifest_and_shard_integrity(tmp_path):
    name = "data/train-00000-of-00001.parquet"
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
        included={"train": {"original": 0, "output": 1}},
        requests=1,
        included_requests=1,
    )
    manifest = dict(
        dataset="anagram-training",
        version="2.0.0",
        schema_version=1,
        splits={"train": split},
        files=[record],
    )
    write_json(tmp_path / "manifest.json", manifest)
    assert verify_manifest(tmp_path, "anagram-training") == manifest
    f.write_bytes(b"x" * record["bytes"])
    with pytest.raises(ValueError, match="SHA-256"):
        verify_manifest(tmp_path, "anagram-training")
    f.rename(f.with_name("train-00001-of-00002.parquet"))
    with pytest.raises(ValueError, match="missing data files"):
        verify_manifest(tmp_path, "anagram-training")
    with pytest.raises(FileNotFoundError):
        shards(tmp_path, "data", "train")


def test_snapshot_membership_and_counts(tmp_path):
    dev = dict.fromkeys(("selection", "reporting", "development"), dict(original=0, output=0))
    dev["calibration"] = dict(original=2, output=1)
    splits = dict(
        dev=dict(roles=dev, included=dev),
        test=dict(
            roles={"test": dict(original=1, output=1)},
            included={"test": dict(original=1, output=1)},
        ),
    )
    manifest = dict(
        dataset="anagram-bench",
        version="2.1.0",
        schema_version=1,
        splits=splits,
        files=[],
    )
    path = tmp_path / "manifest.json"
    write_json(path, manifest)
    info = load_manifest(tmp_path, "anagram-bench")
    assert role_counts(info, "calibration") == (3, 2)
    doc = dict(role="test", task="essay", seen_task=False)
    write_parquet(
        tmp_path / "data/test-00000-of-00001.parquet",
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
