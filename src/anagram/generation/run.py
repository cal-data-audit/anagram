"""Generate new labeled writing from training requests or held-out originals."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pyarrow as pa
import yaml

from ..attribution import document_attribution
from ..data import atomic_file, records, write_json, write_parquet
from ..manifest import manifest_hash
from ..preprocessing import Preprocessor
from ..preprocessing.repetition import word_count
from ..validation import digest, validate_request, validate_witnesses
from .benchmark import benchmark_requests
from .label import Labeler, evidence_parts
from .mirror import substantial_copy, word_ngrams
from .render import document_text
from .router import Router
from .settings import MIN_DOCUMENT_WORDS, REVIEW_MODELS
from .writer import generate_one

SPAN = pa.struct([("start", pa.int64()), ("end", pa.int64()), ("label", pa.string())])
SCHEMA = pa.schema(
    [
        (k, pa.string())
        for k in (
            "document_id",
            "group_id",
            "request_id",
            "split",
            "task",
            "generator",
            "effort",
            "source_id",
            "domain",
            "origin",
            "text",
            "sha256",
            "verdict",
        )
    ]
    + [
        ("ai_share", pa.float64()),
        ("characters", pa.int64()),
        ("spans", pa.list_(SPAN)),
    ]
)
DEFAULTS = {
    "effort": "standard",
    "reviewers": list(REVIEW_MODELS),
    "seed": 0,
    "limit": 1,
    "max_calls": 12,
    "max_writer_tokens": 4096,
    "models": [],
    "tasks": [],
    "request_ids": [],
}


def configuration(path):
    obj = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or set(obj) - set(DEFAULTS) - {"model"}:
        raise ValueError("Unknown generator settings. See examples/training.yaml")
    if "model" in obj:
        if "models" in obj:
            raise ValueError("Choose model or models")
        obj["models"] = [obj.pop("model")]
    cfg = {**DEFAULTS, **obj}
    if not isinstance(cfg["effort"], str) or not cfg["effort"].strip():
        raise ValueError("Expected a generator effort")
    for k in ("limit", "max_calls", "max_writer_tokens", "seed"):
        if type(cfg[k]) is not int or (k != "seed" and cfg[k] < 1):
            raise ValueError(f"Invalid {k}")
    for k in ("tasks", "request_ids", "reviewers", "models"):
        values = cfg[k]
        if (
            not isinstance(values, list)
            or any(not isinstance(s, str) or not s.strip() or s != s.strip() for s in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"Expected a list of unique strings for {k}")
    if not cfg["models"] or not cfg["reviewers"]:
        raise ValueError("Choose at least one writer and one reviewer")
    if cfg["request_ids"] and ("limit" in obj or cfg["tasks"]):
        raise ValueError("Choose request_ids or a limit and optional tasks")
    return cfg


def training_requests(dataset, cfg):
    """Rank by hash so selection is independent of shard layout and library versions."""
    split = "train"
    ids = cfg["request_ids"]
    wanted = set(ids)
    tasks = set(cfg["tasks"])
    selected = []
    known = set()
    for r in records(dataset, "requests", split, columns=["request_id", "split", "task"]):
        if r["split"] != split:
            raise ValueError(f"Request outside the {split} split")
        known.add(r["task"])
        if (not tasks or r["task"] in tasks) and (not ids or r["request_id"] in wanted):
            selected.append(r["request_id"])
    if tasks - known:
        raise ValueError(f"Unknown training tasks {sorted(tasks - known)}")
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate request ID in training data")
    if ids:
        if set(selected) != wanted:
            raise ValueError("A selected training request is absent")
        selected = ids
    else:
        if len(selected) < cfg["limit"]:
            raise ValueError(f"Only {len(selected)} requests match the selection")
        selected.sort(key=lambda s: digest(f"{cfg['seed']}/{s}"))
        selected = selected[: cfg["limit"]]
    wanted = set(selected)
    ready = {}
    for row in records(dataset, "requests", split):
        k = row["request_id"]
        if k in wanted:
            validate_request(row)
            ready[k] = row
            if len(ready) == len(wanted):
                break
    return [ready[k] for k in selected]


def responses_by_id(path, requests, models):
    """Accept one response per writer and request, in any order."""
    outputs = {}
    default = models[0] if len(models) == 1 else None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not isinstance(r, dict) or not isinstance(r.get("request_id"), str):
                raise ValueError("Every response needs a request_id")
            model = r.get("model", default)
            if model not in models:
                raise ValueError("Specify the configured model for each response")
            key = model, r["request_id"]
            if key in outputs:
                raise ValueError("Every model and request_id pair must be unique")
            outputs[key] = r
    if set(outputs) != set(product(models, (q["request_id"] for q in requests))):
        raise ValueError("Provide exactly one response for each writer and request")
    return outputs


def assemble(row, response):
    """Offline responses contain the cleaned reply of each stage before assembly."""
    outputs = response.get("outputs")
    if (
        not isinstance(outputs, list)
        or len(outputs) != len(row["stages"])
        or any(not isinstance(v, str) or not v.strip() for v in outputs)
    ):
        raise ValueError("Supply one cleaned output per request stage")
    text = document_text(row["prefix"] + outputs[-1].strip() + row["suffix"])
    mirrored = False
    if row["mirror"]:
        original = word_ngrams(document_text(row["mirror"]))
        mirrored = substantial_copy(original, text)
        if row["task"] in ("ai_draft_revision", "ai_humanization"):
            mirrored |= substantial_copy(original, document_text(outputs[-2]))
    ends = response.get("ends")
    if not isinstance(ends, list) or not ends or any(type(v) is not int for v in ends):
        raise ValueError("Supply exclusive clause ends in the assembled, rendered document")
    return text, mirrored, ends


def labeled_document(row, model, text, labels):
    key = json.dumps(
        [row["request_id"], model["id"], text], ensure_ascii=False, separators=(",", ":")
    )
    spans = [{k: s[k] for k in ("start", "end", "label")} for s in labels]
    counts = [
        sum(s["end"] - s["start"] for s in spans if s["label"] == name)
        for name in ("H", "AA", "AG")
    ]
    _, share, verdict = document_attribution(counts)
    return {k: row[k] for k in ("request_id", "task", "group_id", "source_id", "domain")} | {
        "document_id": "ext_" + digest(key)[:24],
        "split": row["split"],
        "origin": "output",
        "generator": model["id"],
        "effort": model["effort"],
        "sha256": digest(text),
        "text": text,
        "characters": len(text),
        "ai_share": share,
        "verdict": verdict,
        "spans": spans,
    }


def run(config, dataset, output, *, split="train", responses=None, execute=False):
    if split not in {"train", "dev", "test"}:
        raise ValueError("Choose train, dev or test")
    if Path(output).resolve().is_relative_to(Path(dataset).resolve()):
        raise ValueError("Choose a private output directory outside the source dataset")
    if execute and responses is not None:
        raise ValueError("Use --responses or --execute")
    cfg = configuration(config)
    writers = cfg["models"]
    if execute and any(m.startswith("example/") or "/" not in m for m in writers):
        raise ValueError("Set each writer to a provider/model identifier before using --execute")
    requests = (
        training_requests(dataset, cfg)
        if split == "train"
        else benchmark_requests(dataset, split, cfg)
    )
    inputs = responses_by_id(responses, requests, writers) if responses is not None else None
    output = Path(output)
    mode = "execute" if execute else "responses" if inputs is not None else "plan"
    plan = {
        "split": split,
        "config": cfg,
        "requests": [[r["request_id"], r["sha256"]] for r in requests],
    }
    if (Path(dataset) / "manifest.json").is_file():
        plan["manifest_sha256"] = manifest_hash(dataset)
    metadata = output / "plan.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")) != plan:
        raise ValueError("A different request plan exists in the output directory")
    write_json(metadata, plan)
    with atomic_file(output / "requests.jsonl") as tmp, tmp.open("w", encoding="utf-8") as f:
        for req in requests:
            # Only send a substituted stage at a time. Assembly and checking happen locally.
            fields = {k: req[k] for k in ("request_id", "task", "stages", "prefix", "suffix")}
            if evidence := {str(i): text for i, text in enumerate(evidence_parts(req)) if text}:
                fields["unsegmented_evidence"] = evidence
            f.write(json.dumps(fields, ensure_ascii=False) + "\n")
    summary = {
        "split": split,
        "mode": mode,
        "requests": len(requests),
        "writers": len(writers),
        "jobs": len(requests) * len(writers),
        "calls": 0,
        "cache_hits": 0,
    }
    if mode == "plan":
        return summary

    router = (
        Router(
            output / "responses",
            max_calls=cfg["max_calls"],
            max_writer_tokens=cfg["max_writer_tokens"],
        )
        if execute
        else None
    )
    labeler = Labeler()
    processor = Preprocessor()
    rows = []
    outcomes = []
    for req, writer in product(requests, writers):
        model = {"id": writer, "effort": cfg["effort"]}
        rid = req["request_id"]
        job = {"request_id": rid, "model": writer}
        if router is not None:
            text, steps, copy = generate_one(router, req, model, cfg["reviewers"])
            if not text:
                outcomes.append({**job, "status": steps[-1]["status"]})
                continue
            ends = None
        else:
            text, copy, ends = assemble(req, inputs[writer, rid])
        if copy or word_count(text) < MIN_DOCUMENT_WORDS or not processor(text)["model_inputs"]:
            status = "mirror_overlap" if copy else "insufficient_prose"
            outcomes.append({**job, "status": status})
            continue
        source = (
            req
            if router is not None
            else dict(req, evidence_ends=inputs[writer, rid].get("evidence_ends", {}))
        )
        labels = labeler.label(source, text, ends, router=router, reviewers=cfg["reviewers"])
        validate_witnesses(
            [s["label"] for s in labels],
            [s["human_witnesses"] for s in labels],
            [len(text) for text in evidence_parts(source)],
        )
        doc = labeled_document(req, model, text, labels)
        rows.append(doc)
        outcomes.append({**job, "status": "retained", "document_id": doc["document_id"]})
    if router is not None:
        summary.update(calls=router.calls, cache_hits=router.hits)
    summary.update(retained=len(rows), excluded=summary["jobs"] - len(rows))
    write_parquet(output / "generated.parquet", rows, SCHEMA)
    write_json(output / "outcomes.json", {"summary": summary, "outcomes": outcomes})
    return summary
