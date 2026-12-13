"""Build fresh writing requests from human originals in one benchmark split."""

from ..data import records
from ..sources.readers import digest
from ..sources.restore import document_body, read_cache, request_digest

TOPIC = "derived_topic_mirror"
TASKS = {
    TOPIC: (
        "Give the broad topic of this passage in a short phrase. Omit source wording, "
        "specific examples and the author's conclusions. Return only the topic.\n\n{text}",
        "Write an original blog article about this topic. Choose the details independently. "
        "Use clear language and a coherent structure.\n\n[[anagram:parent]]",
    ),
    "continuation": (
        "Continue the draft with a substantial passage in the same voice. "
        "Return only the new passage.\n\n{text}",
    ),
    "proofreading": (
        "Correct spelling, grammar and punctuation in this draft. Preserve the wording "
        "and return the complete corrected text.\n\n{text}",
    ),
    "editorial_comment": (
        "Choose one feature of the writing and explain how it affects a reader. "
        "Ground your comment in the passage.\n\n{text}",
    ),
    "iterative_revision": (
        "Reorganize this draft to clarify its main point. Preserve the meaning and voice. "
        "Return the complete revised document.\n\n{text}",
        "Trim excess wording and improve the flow. Check the revision against the original "
        "and preserve its meaning. Return the finished text.\n\nOriginal\n{text}"
        "\n\nFirst revision\n[[anagram:parent]]",
    ),
}


def request_for(row, task, text):
    """Only the last stage determines which human prose the writer could see."""
    topic = task == TOPIC
    request = {k: row[k] for k in ("group_id", "split", "domain", "source_id")}
    request.update(
        request_id=f"{task}/{row['document_id']}",
        task=task,
        stages=[stage.format(text=text) for stage in TASKS[task]],
        prefix=text + "\n\n" if task == "continuation" else "",
        suffix="",
        evidence=[] if topic else [text],
        mirror=text if topic else "",
    )
    request["sha256"] = request_digest(request)
    return request


def benchmark_requests(dataset, split, cfg, cache):
    """Sample held-out originals without touching selection or calibration examples."""
    ids = cfg["request_ids"]
    tasks = {key.partition("/")[0] for key in ids} if ids else set(cfg["tasks"] or [TOPIC])
    if tasks - TASKS.keys():
        raise ValueError(f"Choose benchmark tasks from {sorted(TASKS)}")
    roles = {"test"} if split == "test" else {"reporting", "development"}
    cols = ["split", "role", "origin", "document_id", "references"]
    candidates = set()
    for row in records(dataset, "data", split, columns=cols):
        if row["split"] != split:
            raise ValueError(f"Document outside the {split} split")
        if row["origin"] == "original" and row["role"] in roles:
            if cfg["public_only"] and row["references"]:
                continue
            candidates.update(f"{task}/{row['document_id']}" for task in tasks)
    if ids:
        if not set(ids) <= candidates:
            raise ValueError(f"Expected eligible {split} originals in task/document_id format")
    else:
        if cfg["limit"] > len(candidates):
            raise ValueError(f"Only {len(candidates)} requests match the selection")
        ids = sorted(candidates, key=lambda key: digest(f"{cfg['seed']}/{key}"))[: cfg["limit"]]
    selected = {key.partition("/")[2] for key in ids}
    values = {} if cfg["public_only"] else read_cache(dataset, cache)
    docs = {}
    for row in records(dataset, "data", split):
        if row["document_id"] in selected:
            if set(row["references"]) - values.keys():
                raise ValueError("Restore selected originals and pass --cache")
            docs[row["document_id"]] = row, document_body(row, values)
            if len(docs) == len(selected):
                break
    requests = []
    for key in ids:
        task, _, source = key.partition("/")
        row, text = docs[source]
        requests.append(request_for(row, task, text))
    return requests
