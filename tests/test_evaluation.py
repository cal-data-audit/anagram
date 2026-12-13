"""Run the complete evaluator offline with a small, independent snapshot."""

import csv
import json
from pathlib import Path

import pyarrow as pa
import pytest

from anagram.attribution import _SENTENCE_END
from anagram.cli import main
from anagram.data import write_json, write_parquet
from anagram.detector import checkpoints
from anagram.evaluation import score
from anagram.evaluation.report import evaluate
from anagram.evaluation.tables import export
from anagram.sources.readers import digest

PROSE = (Path(__file__).parents[1] / "examples/input.txt").read_text().strip()


def document(key, role, label, *, restricted=False):
    return {
        "document_id": key,
        "role": role,
        "split": "test" if role == "test" else "dev",
        "origin": "original" if label == "H" else "output",
        "verdict": {"H": "Human", "AA": "Mixed", "AG": "AI"}[label],
        "generator": None if label == "H" else "example",
        "task": "example",
        "seen_task": False,
        "text": None if restricted else PROSE,
        "characters": len(PROSE),
        "sha256": digest(PROSE),
        "spans": [dict(start=0, end=len(PROSE), label=label)],
        "references": ["private"] if restricted else [],
    }


@pytest.fixture
def bench(tmp_path):
    root = tmp_path / "bench"
    splits = {}
    for split, role in (("dev", "calibration"), ("test", "test")):
        rows = [
            document(split + "1", role, "H"),
            document(split + "2", role, "AG"),
            document(split + "3", role, "AA"),
            document(split + "4", role, "H", restricted=True),
        ]
        counts = {role: dict(original=2, output=2)}
        included = {role: dict(original=1, output=2)}
        if split == "dev":
            rows.append(document("other", "reporting", "H", restricted=True))
            for name in ("reporting", "development", "selection"):
                counts[name] = dict(original=int(name == "reporting"), output=0)
                included[name] = dict(original=0, output=0)
        splits[split] = dict(roles=counts, included=included)
        write_parquet(root / f"data/{split}-00000-of-00001.parquet", rows)
    write_json(
        root / "manifest.json",
        dict(dataset="anagram-bench", schema_version=1, version="2.0", splits=splits, files=[]),
    )
    return root


def predictions(directory, *, subset=False, **fields):
    write_parquet(
        directory / "calibration.parquet",
        [dict(document_id=f"dev{i}", score=0.2) for i in ([1] if subset else [4, 1])],
    )
    rows = [
        dict(document_id=f"test{i}", score=i / 4, **{k: v[i - 1] for k, v in fields.items()})
        for i in ([3, 1, 2] if subset else [3, 1, 4, 2])
    ]
    write_parquet(directory / "test.parquet", rows)


def test_document_scores_only(bench, tmp_path, capsys):
    directory = tmp_path / "scores"
    predictions(directory)
    report = tmp_path / "report.json"
    main(
        [
            "evaluate",
            "--benchmark",
            str(bench),
            "--predictions",
            str(directory),
            "--output",
            str(report),
        ]
    )
    assert "full benchmark" in capsys.readouterr().out
    result = json.loads(report.read_text())
    assert result["calibration_documents"] == 2
    assert result["test_documents"] == 4
    detector = result["detectors"]["custom"]
    assert detector["native"] is None
    point = detector["operating_points"][0]
    assert point["calibration_originals"] == 2 and point["original_fpr"]["count"] == 2
    assert point["mixed_flagged"]["count"] == 1
    with pytest.raises(ValueError, match="membership"):
        evaluate(bench, predictions=directory, available_only=True)


def test_subset_scope_and_snapshot_guard(bench, tmp_path):
    predictions(tmp_path, subset=True, verdict=["Human", "AI", "Mixed"])
    result = evaluate(bench, predictions=tmp_path, available_only=True)
    assert result["scope"] == "available" and result["test_documents"] == 3
    assert result["detectors"]["custom"]["outputs"]["native"]["macro_f1"] == pytest.approx(2 / 3)
    export(result, tmp_path / "tables")
    with (tmp_path / "tables/operating-points.csv").open() as stream:
        assert all(
            r["scope"] == "available" and r["original_total"] == "1" for r in csv.DictReader(stream)
        )
    with pytest.raises(ValueError, match="membership"):
        evaluate(bench, predictions=tmp_path)
    table = pa.table({"document_id": ["dev1"], "score": [0.1]})
    for key, error in [
        (b"benchmark_manifest", "snapshot"),
        (b"scope", "scope"),
        (b"run_key", "different model"),
    ]:
        write_parquet(
            tmp_path / "calibration.parquet", table.replace_schema_metadata({key: b"other"})
        )
        with pytest.raises(ValueError, match=error):
            evaluate(bench, predictions=tmp_path, available_only=True)


def test_sentence_support_comes_from_gold_spans(bench, tmp_path):
    n = len(_SENTENCE_END.findall(PROSE))
    aa = [0] * 12
    ag = [0] * 12
    aa[5] = ag[10] = n
    predictions(tmp_path, sentence_confusion=[None, ag, aa, None])
    report = evaluate(bench, predictions=tmp_path)
    metrics = report["detectors"]["custom"]["outputs"]["sentences"]
    assert metrics["support"] == [0, n, n] and metrics["accuracy"] == 1.0
    ag[10] -= 1
    predictions(tmp_path, sentence_confusion=[None, ag, aa, None])
    with pytest.raises(ValueError, match="test2"):
        evaluate(bench, predictions=tmp_path)


def test_local_model_preflight_and_in_memory_evaluation(bench, monkeypatch, tmp_path):
    def unavailable(*args, **kwargs):
        pytest.fail("A missing publisher field should be detected before loading weights")

    monkeypatch.setattr(checkpoints, "checkpoint_path", unavailable)
    with pytest.raises(ValueError, match="available-only"):
        evaluate(bench)
    seen = []

    def batch(model, processor, rows):
        for row in rows:
            k = row["document_id"]
            seen.append(k)
            yield {"document_id": k, "score": 0.3, "verdict": "Human", "sentence_confusion": None}

    inference = pytest.importorskip("anagram.detector.inference")
    monkeypatch.setattr(inference, "score_batch", batch)
    monkeypatch.setattr(checkpoints, "checkpoint_path", lambda model: tmp_path)
    monkeypatch.setattr(checkpoints, "load_model", lambda *a, **kw: object())
    result = evaluate(bench, model="local", available_only=True)
    assert result["detectors"]["local"]["native"]["original_fpr"]["rate"] == 0.0
    assert seen == ["dev1", "dev2", "dev3", "test1", "test2", "test3"]
    assert set(bench.iterdir()) == {bench / "data", bench / "manifest.json"}
    with pytest.raises(ValueError, match="outside"):
        score.run(bench, None, "local", bench / "out", available_only=True)
