"""Export machine-readable report tables. Rates and F1 are on a zero-to-one scale."""

from __future__ import annotations

import csv
from pathlib import Path

from ..data import atomic_file


def _write(folder, name, rows):
    data = list(rows)
    if not data:
        return
    with (
        atomic_file(folder / f"{name}.csv") as tmp,
        tmp.open("w", encoding="utf-8", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def _flags(result):
    return {
        f"{prefix}_{suffix}": result[key][attribute]
        for key, prefix in [
            ("original_fpr", "original"),
            ("mixed_flagged", "mixed"),
            ("ai_recall", "ai"),
        ]
        for attribute, suffix in [("flagged", "flags"), ("count", "total"), ("rate", "rate")]
    }


def _doc_rows(report):
    for name, record in report["detectors"].items():
        for scope, group, r in _groups(record):
            native = r.get("native", {})
            fitted = r.get("fitted", {})
            h, m, a = r["support"]
            yield dict(
                detector=name,
                scope=scope,
                group=group,
                documents=r["documents"],
                human=h,
                mixed=m,
                ai=a,
                calibration_budget=report["budget"],
                mixed_flagged=r["mixed_flagged"]["rate"],
                ai_flagged=r["ai_recall"]["rate"],
                native_accuracy=native.get("accuracy"),
                native_macro_f1=native.get("macro_f1"),
                fitted_accuracy=fitted.get("accuracy"),
                fitted_macro_f1=fitted.get("macro_f1"),
            )


def _groups(record):
    for name in ("outputs", "trained_tasks", "held_out_tasks"):
        yield "overall", name, record[name]
    for name in ("by_task", "by_generator"):
        for group, r in record[name].items():
            yield name, group, r


def _sentence_rows(report):
    for name, record in report["detectors"].items():
        for scope, group, r in _groups(record):
            if "sentences" not in r:
                continue
            s = r["sentences"]
            h, m, a = s["support"]
            hr, mr, ar = s["recall"]
            yield dict(
                detector=name,
                scope=scope,
                group=group,
                sentences=s["count"],
                human=h,
                assisted=m,
                generated=a,
                accuracy=s["accuracy"],
                macro_f1=s["macro_f1"],
                human_recall=hr,
                assisted_recall=mr,
                generated_recall=ar,
            )


def _operating_points(report):
    for name, r in report["detectors"].items():
        for point in [None, *r["operating_points"]]:
            if point is None and r["native"] is None:
                continue
            thresholds = point or {}
            yield dict(
                detector=name,
                rule="native" if point is None else "dev",
                auroc=r["endpoint_auroc"],
                original_vs_ai_auroc=r["original_vs_ai_auroc"],
                budget=thresholds.get("budget"),
                cutoff=thresholds.get("cutoff"),
                calibration_flags=thresholds.get("calibration_flags"),
                calibration_originals=thresholds.get("calibration_originals"),
                **_flags(point or r["native"]),
            )


def export(report, output):
    """Write flat tables with explicit denominators and separate native and fitted columns."""
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    for name, fn in [
        ("operating-points", _operating_points),
        ("documents", _doc_rows),
        ("sentences", _sentence_rows),
    ]:
        rows = (
            {"version": report["benchmark_version"], "scope": report["scope"], **row}
            for row in fn(report)
        )
        _write(output, name, rows)
