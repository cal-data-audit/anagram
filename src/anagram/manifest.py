"""Dataset layout and populations shared by the readers and checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .validation import check

ROLES = {
    "train": {"train"},
    "dev": {"selection", "calibration", "reporting", "development"},
    "test": {"test"},
}


def table_dir(root, table):
    if table == "restoration":
        return Path(root) / "sources" / "restoration"
    if table not in ("data", "requests"):
        raise ValueError(f"Unknown dataset table {table}")
    return Path(root) / table


def manifest_hash(root):
    return hashlib.sha256((Path(root) / "manifest.json").read_bytes()).hexdigest()


def _population(split, spec):
    roles = spec.get("roles") if isinstance(spec, dict) else None
    check(isinstance(roles, dict) and roles.keys() == ROLES[split], f"Invalid {split} roles")
    included = spec.get("included")
    check(
        isinstance(included, dict) and included.keys() == roles.keys(), f"Invalid {split} coverage"
    )
    kinds = {"original", "output"}
    for role, counts in roles.items():
        available = included[role]
        check(
            isinstance(counts, dict)
            and isinstance(available, dict)
            and counts.keys() == available.keys() == kinds
            and all(type(d[k]) is int for k in kinds for d in (counts, available))
            and all(0 <= available[k] <= counts[k] for k in kinds),
            f"Invalid {role} counts in manifest",
        )
    if split == "train":
        check(
            type(spec.get("requests")) is int
            and type(spec.get("included_requests")) is int
            and 0 <= spec["included_requests"] <= spec["requests"],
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
        and info["schema_version"] == 1
        and isinstance(info.get("version"), str)
        and info["version"].strip()
        and isinstance(info.get("files"), list),
        f"Unexpected dataset or manifest format in {path}",
    )
    splits = info.get("splits")
    expected = {"train"} if dataset == "anagram-training" else {"dev", "test"}
    check(isinstance(splits, dict) and splits.keys() == expected, f"Invalid splits in {path}")
    for split, spec in splits.items():
        _population(split, spec)
    return info


def role_counts(manifest, role, *, available_only=False):
    """Return document and human-original counts for one scoring or fitting role."""
    split = role if role in ("train", "test") else "dev"
    section = "included" if available_only else "roles"
    counts = manifest["splits"][split][section][role]
    return counts["original"] + counts["output"], counts["original"]
