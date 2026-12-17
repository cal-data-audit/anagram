"""Dataset layout and populations shared by the readers and checks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .validation import check

MONTH = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")
ROLES = {
    "train": {"train"},
    "dev": {"selection", "calibration", "reporting", "development"},
    "test": {"test"},
}


def manifest_hash(root):
    return hashlib.sha256((Path(root) / "manifest.json").read_bytes()).hexdigest()


def _population(split, spec):
    roles = spec.get("roles") if isinstance(spec, dict) else None
    check(isinstance(roles, dict) and roles.keys() == ROLES[split], f"Invalid {split} roles")
    for role, counts in roles.items():
        check(
            isinstance(counts, dict)
            and counts.keys() == {"original", "output"}
            and all(type(n) is int and n >= 0 for n in counts.values()),
            f"Invalid {role} counts in manifest",
        )
    if split == "train":
        check(
            type(spec.get("requests")) is int and spec["requests"] >= 0,
            "Invalid request counts in manifest",
        )


def load_manifest(root, dataset):
    """Check the schema independently of the snapshot version."""
    path = Path(root) / "manifest.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    check(
        isinstance(info, dict)
        and info.get("dataset") == dataset
        and type(info.get("schema_version")) is int
        and info["schema_version"] == 2
        and isinstance(info.get("version"), str)
        and MONTH.fullmatch(info["version"])
        and isinstance(info.get("files"), list),
        f"Unexpected dataset or manifest format in {path}",
    )
    splits = info.get("splits")
    expected = {"train"} if dataset == "anagram-training" else {"dev", "test"}
    check(isinstance(splits, dict) and splits.keys() == expected, f"Invalid splits in {path}")
    for split, spec in splits.items():
        _population(split, spec)
    return info


def training_manifests(training, benchmark):
    """Pair training examples with the development data from the same release."""
    train = load_manifest(training, "anagram-training")
    bench = load_manifest(benchmark, "anagram-bench")
    check(train["version"] == bench["version"], "Choose matching training and benchmark revisions")
    return train, bench


def role_counts(manifest, role):
    """Return document and human-original counts for one scoring or fitting role."""
    split = role if role in ("train", "test") else "dev"
    counts = manifest["splits"][split]["roles"][role]
    return counts["original"] + counts["output"], counts["original"]
