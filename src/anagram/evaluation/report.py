"""Strict ID-aligned evaluation with thresholds fitted on calibration examples only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..attribution import project_gold, sentence_votes
from ..data import examples, records
from ..manifest import load_manifest, manifest_hash, role_counts
from ..preprocessing import Preprocessor
from .metrics import (
    CLASSES,
    auroc,
    classification,
    confusion,
    cutoff,
    fit_upper,
    flag_rate,
    labels,
    three_way,
)


@dataclass
class Panel:
    ids: list[str]
    gold: np.ndarray
    original: np.ndarray
    seen: np.ndarray
    task: np.ndarray
    generator: np.ndarray

    @classmethod
    def load(cls, benchmark, split, manifest=None, *, available_only=False):
        if manifest is None:
            manifest = load_manifest(benchmark, "anagram-bench")
        cols = ["document_id", "verdict", "role", "origin", "seen_task", "task", "generator"]
        if available_only:
            cols.append("references")
        data = [
            r
            for r in records(
                benchmark, "data", "dev" if split == "calibration" else split, columns=cols
            )
            if r["role"] == split and (not available_only or not r["references"])
        ]
        ids = [r["document_id"] for r in data]
        gold = labels(r["verdict"] for r in data)
        original = np.array([r["origin"] == "original" for r in data], dtype=bool)
        if (
            len(set(ids)) != len(ids)
            or (len(ids), int(original.sum()))
            != role_counts(manifest, split, available_only=available_only)
            or any(r["origin"] not in ("original", "output") for r in data)
            or gold[original].any()
        ):
            raise ValueError(f"Inconsistent {split} membership. Run anagram verify.")
        return cls(
            ids,
            gold,
            original,
            np.array([r["seen_task"] is True for r in data]),
            np.array([r["task"] for r in data]),
            np.array([r["generator"] or "" for r in data]),
        )


def read_predictions(path, panel, *, calibration=False):
    """Calibration can omit all outputs for a binary-only detector."""
    if isinstance(path, pa.Table):
        table = path
        path = "model output"
    else:
        table = pq.read_table(path)
    required = {"document_id", "score"}
    if missing := required - set(table.column_names):
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    by_id = {r["document_id"]: r for r in table.to_pylist()}
    if len(by_id) != len(table):
        raise ValueError(f"Duplicate prediction ID in {path}")
    wanted = set(panel.ids)
    if calibration and len(by_id) == int(panel.original.sum()):
        wanted = set(np.asarray(panel.ids)[panel.original])
    if by_id.keys() != wanted:
        raise ValueError(
            f"Invalid membership in {path} ({len(wanted - by_id.keys())} missing, {len(by_id.keys() - wanted)} unexpected)"
        )
    rows = [by_id[i] for i in panel.ids if i in by_id]
    if not rows or any(type(r["score"]) not in (int, float) for r in rows):
        raise ValueError(f"Expected numeric prediction scores in {path}")
    scores = np.asarray([r["score"] for r in rows], dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite or invalid prediction score in {path}")
    if calibration:
        if len(rows) == len(panel.ids):
            return scores[panel.original], scores[~panel.original]
        return scores, None
    verdict = labels(r["verdict"] for r in rows) if "verdict" in table.column_names else None
    sentence = None
    matrices = [r.get("sentence_confusion") for r in rows]
    if any(x is not None for x in matrices):
        sentence = np.zeros((len(panel.ids), 3, 4), dtype=np.int64)
        for i, cm in enumerate(matrices):
            if panel.original[i] and cm is None:
                continue
            array = np.asarray(cm)
            if (
                panel.original[i]
                or array.shape != (12,)
                or array.dtype.kind not in "iu"
                or np.any(array < 0)
                or np.any(array > np.iinfo(np.int32).max)
            ):
                raise ValueError(f"Invalid sentence counts for {panel.ids[i]}")
            sentence[i] = array.reshape(3, 4)
    return scores, verdict, sentence


def binary(panel, flags):
    return {
        name: flag_rate(flags, mask)
        for name, mask in (
            ("original_fpr", panel.original),
            ("ai_recall", panel.gold == 2),
            ("mixed_flagged", panel.gold == 1),
            ("involved_flagged", panel.gold != 0),
        )
    }


def performance(panel, mask, flags, called, calibrated, sentence):
    info = {
        "documents": int(mask.sum()),
        "support": np.bincount(panel.gold[mask], minlength=3).tolist(),
        "ai_recall": flag_rate(flags, mask & (panel.gold == 2)),
        "mixed_flagged": flag_rate(flags, mask & (panel.gold == 1)),
    }
    for key, pred in [("native", called), ("fitted", calibrated)]:
        if pred is not None:
            info[key] = classification(confusion(panel.gold[mask], pred[mask]))
    if sentence is not None:
        info["sentences"] = classification(sentence[mask].sum(axis=0))
    return info


def sentence_support(benchmark, panel, cache, available_only):
    """Derive strict gold majorities directly from the prepared passages and spans."""
    processor = Preprocessor()
    support = np.zeros((len(panel.ids), 3), dtype=np.int64)
    index = {key: i for i, key in enumerate(panel.ids)}
    for row in examples(
        benchmark, "test", cache=cache, public_only=available_only, origins={"output"}
    ):
        i = index[row["document_id"]]
        for part in processor(row["text"])["model_inputs"]:
            text = part["text"]
            gold = project_gold(text, part["source_map"], row["text"], row["spans"])
            mask = np.fromiter((not c.isspace() for c in text), bool, len(text))
            _, _, (votes,) = sentence_votes(text, mask & (gold >= 0), gold)
            support[i] += np.bincount(votes, minlength=4)[:3]
    return support


def check_sentence_support(panel, counts, support):
    """Count every eligible sentence, including predictions without a majority."""
    changed = np.any(counts.sum(axis=2) != support, axis=1)
    if changed.any():
        first = panel.ids[np.flatnonzero(changed)[0]]
        raise ValueError(
            f"Sentence support differs for {int(changed.sum())} documents including {first}. "
            "Use the benchmark majority vote and keep predictions without a majority in column four."
        )


def evaluate_detector(dev, test, calibration, predictions, *, budget):
    control, output = calibration
    scores, verdict, sentence = predictions
    ai = scores[test.gold == 2]
    report = {
        "endpoint_auroc": auroc(scores[test.gold == 0], ai),
        "original_vs_ai_auroc": auroc(scores[test.original], ai),
        "native": binary(test, verdict != 0) if verdict is not None else None,
        "operating_points": [],
    }
    for cap in sorted({budget, 0.01, 0.001, 0.0001}, reverse=True):
        threshold = cutoff(control, cap)
        report["operating_points"].append(
            {
                "budget": cap,
                "cutoff": threshold,
                "calibration_originals": len(control),
                "calibration_flags": int((control > threshold).sum()),
                **binary(test, scores > threshold),
            }
        )
    low = cutoff(control, budget)
    flags = scores > low
    fitted = None
    if output is not None and len(output):
        gold = dev.gold[~dev.original]
        high = fit_upper(output, gold, low)
        fitted = three_way(scores, low, high)
        report["three_way_cutoffs"] = {
            "lower": low,
            "upper": high,
            "calibration_outputs": len(output),
            "macro_f1_on_calibration_outputs": classification(
                confusion(gold, three_way(output, low, high))
            )["macro_f1"],
        }
    doc_verdict = (
        verdict if output is not None or (verdict is not None and np.any(verdict == 1)) else None
    )
    writer = ~test.original

    def group(mask):
        return performance(test, mask, flags, doc_verdict, fitted, sentence)

    report["outputs"] = group(writer)
    report["trained_tasks"] = group(writer & test.seen)
    report["held_out_tasks"] = group(writer & ~test.seen)
    for key, axis in [("by_task", test.task), ("by_generator", test.generator)]:
        report[key] = {str(k): group(writer & (axis == k)) for k in np.unique(axis[writer])}
    return report


def evaluate(
    benchmark: Path,
    *,
    model=None,
    predictions=None,
    budget=0.01,
    cache=None,
    available_only=False,
    device="cpu",
    graphs=False,
):
    """Run one local checkpoint or evaluate user-supplied predictions."""
    if not 0 <= budget < 1:
        raise ValueError("Expected a calibration budget in [0, 1)")
    if cache is not None and available_only:
        raise ValueError("Choose --cache for restored text or --available-only for included text")
    benchmark = Path(benchmark)
    manifest = load_manifest(benchmark, "anagram-bench")
    snapshot = manifest_hash(benchmark)
    scope = "available" if available_only else "full"
    dev, test = (
        Panel.load(benchmark, s, manifest, available_only=available_only)
        for s in ("calibration", "test")
    )
    if set(dev.ids) & set(test.ids):
        raise ValueError("Calibration and test IDs overlap")
    if not dev.original.any() or not test.original.any() or test.original.all():
        raise ValueError("Need calibration originals, test originals and test outputs")
    if predictions is None:
        from .score import run

        name = str(model or "anagram-0.4b")
        sources = run(
            benchmark, cache, name, device=device, graphs=graphs, available_only=available_only
        )
    else:
        name = str(model or "custom")
        sources = {}
        keys = set()
        for split in ("calibration", "test"):
            path = Path(predictions) / f"{split}.parquet"
            metadata = pq.read_schema(path).metadata or {}
            if metadata.get(b"benchmark_manifest", snapshot.encode()) != snapshot.encode():
                raise ValueError(f"{path} was scored on a different benchmark snapshot")
            if metadata.get(b"scope", scope.encode()) != scope.encode():
                raise ValueError(
                    f"{path} has a different evaluation scope. Check --available-only."
                )
            keys.add(metadata.get(b"run_key"))
            sources[split] = path
        if len(keys) != 1:
            raise ValueError("Prediction files came from different model runs")
    calibration = read_predictions(sources["calibration"], dev, calibration=True)
    results = read_predictions(sources["test"], test)
    if predictions is not None and results[2] is not None:
        support = sentence_support(benchmark, test, cache, available_only)
        check_sentence_support(test, results[2], support)
    return {
        "benchmark_version": manifest["version"],
        "benchmark_manifest": snapshot,
        "scope": scope,
        "calibration_documents": sum(len(group) for group in calibration if group is not None),
        "test_documents": len(test.ids),
        "document_labels": list(CLASSES),
        "sentence_labels": ["H", "AA", "AG"],
        "budget": budget,
        "detectors": {name: evaluate_detector(dev, test, calibration, results, budget=budget)},
    }


def render(report):
    def fmt(x):
        return f"{100 * x:.2f}%" if x is not None else "—"

    scope = "included text subset" if report["scope"] == "available" else "full benchmark"
    lines = [
        f"AnagramBench {report['benchmark_version']} ({scope})   "
        f"{report['calibration_documents']:,} calibration / {report['test_documents']:,} test documents",
        f"Calibration budget {report['budget']:.3%} on human originals",
    ]
    for name, result in report["detectors"].items():
        lines += [
            f"{name}   AUROC {fmt(result['endpoint_auroc'])}",
            "Decision          Test FPR     Mixed flagged     AI recall",
        ]
        fit = next(p for p in result["operating_points"] if p["budget"] == report["budget"])
        for rule, point in [("Dev cutoff", fit), ("Native", result["native"])]:
            if point is not None:
                lines.append(
                    f"{rule:<16} {fmt(point['original_fpr']['rate']):>9}"
                    f" {fmt(point['mixed_flagged']['rate']):>17} {fmt(point['ai_recall']['rate']):>13}"
                )
        group = result["outputs"]
        for key, label in [
            ("native", "Native document"),
            ("fitted", "Fitted document"),
            ("sentences", "Sentence"),
        ]:
            if key in group:
                lines.append(
                    f"{label} macro-F1 on generator outputs   {fmt(group[key]['macro_f1'])}"
                )
    return "\n".join(lines)
