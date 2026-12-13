"""Stream publisher archives locally. Only selected records become inputs."""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import io
import json
import re
import subprocess
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

from .events import cursor_prefix, reading_text
from .render import document_text


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def review_text(source, field, value):
    if field == "owner":
        return document_text("rendered_prose", value)
    return document_text(source, value)


def indexed_reviews(path, records):
    """Read selected lines of the publisher editions from a local Parquet index.

    Each record carries file, line (one based), body and optionally owner.
    Columns contain original, unrendered strings.
    """
    import pyarrow.parquet as pq

    target = defaultdict(list)
    for r in records:
        if r["source_id"] in {"amazon_reviews_2018", "amazon_reviews_2023", "google_local_2021"}:
            target[r["file"], r["line"]].append(r)
    dataset = pq.ParquetFile(path)
    columns = dataset.schema_arrow.names
    if not {"file", "line", "body"} <= set(columns):
        raise ValueError("A review index needs file, line and body columns")
    wanted = ["file", "line", "body"] + (["owner"] if "owner" in columns else [])
    result = {}
    for batch in dataset.iter_batches(4096, columns=wanted):
        for row in batch.to_pylist():
            for rec in target.get((row["file"], row["line"]), ()):
                value = row.get(rec["field"])
                if value is None:
                    continue
                if not isinstance(value, str):
                    raise ValueError("Expected the original review or owner text as a string")
                text = review_text(rec["source_id"], rec["field"], value)
                if digest(text) != rec["sha256"]:
                    raise ValueError(f"Review index checksum mismatch for {rec['ref']}")
                result[rec["ref"]] = text
    return result


def _reviews(path, source, locators):
    wanted = defaultdict(list)
    for r in locators:
        wanted[r["line"]].append(r)
    last = max(wanted)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as rows:
        for i, line in enumerate(rows, 1):
            if i in wanted:
                row = json.loads(line)
                for r in wanted[i]:
                    if r["field"] == "owner":
                        text = (row.get("resp") or {}).get("text")
                        text = review_text(source, r["field"], text)
                    else:
                        field = "reviewText" if source == "amazon_reviews_2018" else "text"
                        text = review_text(source, r["field"], row.get(field))
                    yield r["record_sha256"], r["field"], text
            if i >= last:
                break


def _food_rows(raw, table):
    """Accept the publisher ZIP or an extracted CSV pair."""
    csv_name = table + ".csv"
    if (raw / csv_name).is_file():
        with (raw / csv_name).open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
        return
    path = raw / "food.zip"
    if not path.exists():
        path = raw / (csv_name + ".zip")
    with zipfile.ZipFile(path) as archive, archive.open(csv_name) as stream:
        yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))


def _food(raw, source, expected):
    if source == "food_com_recipes":
        for r in _food_rows(raw, "RAW_recipes"):
            key = digest(r["id"])
            if key in expected:
                yield key, "name", r["name"]
                yield key, "minutes", r["minutes"]
                ingredients = ast.literal_eval(r["ingredients"])
                for i, item in enumerate(ingredients):
                    yield key, f"ingredient-{i}", item
    else:
        for n, r in enumerate(_food_rows(raw, "RAW_interactions")):
            key = digest(f"RAW_interactions.csv:{n}")
            if key in expected:
                yield key, "rating", r["rating"]
                yield key, "body", document_text(source, r["review"])


def _aeslc(path, source, expected):
    with tarfile.open(path, "r:gz") as archive:
        for m in archive:
            match = re.search(r"/enron_subject_line/((?:train|dev|test)/[^/]+)\.subject$", m.name)
            if m.isfile() and match and (key := digest(match[1])) in expected:
                text = archive.extractfile(m).read().decode().split("\n\n@subject\n", 1)[0]
                yield key, "body", document_text(source, text)


def _coauthor(path, expected):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".jsonl") or (key := digest(Path(name).stem)) not in expected:
                continue
            events = []
            with archive.open(name) as stream:
                for line in stream:
                    events.append(json.loads(line))
                    if events[-1]["eventName"] == "suggestion-get":
                        break
            if pair := cursor_prefix(events):
                yield key, "starter", pair[0]
                yield key, "before", pair[1]


def _scruples(path, source, expected):
    with tarfile.open(path) as archive:
        for m in archive:
            if m.isfile() and re.fullmatch(
                r"anecdotes/(dev|test|train)\.scruples-anecdotes\.jsonl", m.name
            ):
                for line in archive.extractfile(m):
                    r = json.loads(line)
                    if (key := digest(r["id"])) in expected:
                        yield key, "body", document_text(source, r["text"])


def _letters(path, source, expected):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if re.fullmatch(r"[^/]*XML files by collection/[^/]+\.xml", name):
                for letter in ElementTree.fromstring(archive.read(name)).iter("TEI"):
                    uid = letter.attrib["{http://www.w3.org/XML/1998/namespace}id"]
                    key = digest("corpus_of_early_english_correspondence_e/" + uid)
                    if key in expected:
                        yield (
                            key,
                            "body",
                            document_text(source, reading_text(letter.find("text"))),
                        )


def _editlens(path, expected):
    try:
        data = subprocess.run(
            ["pdftotext", "-layout", str(path.resolve()), "-"],
            check=True,
            capture_output=True,
            timeout=120,
        ).stdout.decode("utf-8")
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Install Poppler's pdftotext to read the EditLens instruction tables."
        ) from exc
    for line in data.splitlines():
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) >= 2 and (key := digest(parts[0])) in expected:
            yield key, "instruction", parts[0]


def fields(path: Path, source: str, locators: list[dict]):
    """Yield (record hash, field name, rendered value) from one local edition."""
    expected = {r["record_sha256"] for r in locators}
    if source in {"amazon_reviews_2018", "amazon_reviews_2023", "google_local_2021"}:
        yield from _reviews(path, source, locators)
    elif source in {"food_com_reviews", "food_com_recipes"}:
        yield from _food(path.parent, source, expected)
    elif source == "aeslc_enron_emails":
        yield from _aeslc(path, source, expected)
    elif source == "coauthor_sessions":
        yield from _coauthor(path, expected)
    elif source == "scruples_anecdotes":
        yield from _scruples(path, source, expected)
    elif source == "ceeces_letters":
        yield from _letters(path, source, expected)
    elif source == "pelic_learner_writing":
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if (key := digest("pelic/" + r["answer_id"])) in expected:
                    yield key, "body", document_text(source, r["text"])
    elif source == "openstax_textbooks_2022":
        for key in expected:
            yield key, "body", document_text(source, path.read_bytes().decode())
    elif source == "editlens":
        yield from _editlens(path, expected)
    else:
        raise ValueError(f"Unknown source {source!r}")
