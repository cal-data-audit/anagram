import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from anagram.cli import main
from anagram.data import write_json, write_parquet
from anagram.generation.boundaries import parse_starts, split_text, windows
from anagram.generation.editor import decision
from anagram.generation.label import Labeler, intervals
from anagram.generation.router import Router
from anagram.generation.run import assemble, configuration, run
from anagram.generation.writer import writing
from anagram.validation import digest, request_digest

WRITER = "local/writer"
REVIEWER = "local/reviewer"
PROSE = (Path(__file__).parents[1] / "examples/input.txt").read_text(encoding="utf8").strip()
VOTE = {
    "action": "whole",
    "first_line": 0,
    "last_line": 0,
    "opening_anchor": "",
    "closing_anchor": "",
}


def example():
    request = dict(
        request_id="req_a",
        task="derived_topic_mirror",
        source_id="example",
        split="train",
        domain="Writing",
        group_id="group",
        added_month="2026-11",
        stages=["Choose a topic.", "Write [[anagram:parent]]"],
        prefix="",
        suffix="",
        mirror="private copy check",
        evidence=[],
    )
    request["sha256"] = request_digest(request)
    return request


def reply(text, model=REVIEWER):
    return {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def fixture(tmp_path):
    root = tmp_path / "training"
    write_parquet(root / "requests/train-2026-11.parquet", [example()])
    config = tmp_path / "plan.json"
    write_json(
        config,
        dict(model=WRITER, reviewers=[REVIEWER], request_ids=["req_a"], max_writer_tokens=800),
    )
    return config, root, tmp_path / "output"


def test_plan_and_local_responses_do_not_contact_a_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def fail(*args, **kwargs):
        pytest.fail("unexpected API call")

    monkeypatch.setattr("requests.post", fail)
    config, root, out = fixture(tmp_path)
    assert run(config, root, out)["mode"] == "plan"
    assert "private copy check" not in (out / "requests.jsonl").read_text()
    record = dict(request_id="req_a", outputs=["Birthday", PROSE], ends=[len(PROSE)])
    path = tmp_path / "local.jsonl"
    path.write_text(json.dumps(record) + "\n")
    result = run(config, root, out, responses=path)
    assert result["retained"] == 1 and result["calls"] == 0
    row = pq.read_table(out / "generated.parquet").to_pylist()[0]
    assert row["verdict"] == "AI" and row["ai_share"] == 1
    assert row["split"] == "train" and row["text"] == PROSE
    path.write_text((json.dumps(record) + "\n") * 2)
    with pytest.raises(ValueError, match="unique"):
        run(config, root, out, responses=path)
    with pytest.raises(ValueError, match="outside"):
        run(config, root, root / "out")


def test_staged_writer_editor_and_clause_review_with_local_stub(tmp_path, monkeypatch):
    config, root, out = fixture(tmp_path)
    bodies = []

    def stub(url, *, headers, json, allow_redirects, timeout):
        body = json
        assert not allow_redirects
        assert "private copy check" not in str(body)
        bodies.append(body)
        if body["model"] == WRITER:
            assert body["max_tokens"] == 800
            prompt = body["messages"][-1]["content"]
            if prompt == "Choose a topic.":
                result = reply("My birthday", WRITER)
            else:
                assert prompt == "Write My birthday"
                result = reply(PROSE, WRITER)
        else:
            assert body["model"] == REVIEWER
            if body["response_format"]["json_schema"]["name"] == "clause_start_quotes":
                result = reply('{"starts":["Grandma put"]}')
            else:
                result = reply(
                    '{"action":"whole","first_line":0,"last_line":0,"opening_anchor":"","closing_anchor":""}'
                )
        result["choices"][0]["message"]["reasoning"] = "transient"
        return SimpleNamespace(status_code=200, json=lambda: result)

    monkeypatch.setenv("OPENROUTER_API_KEY", "placeholder")
    monkeypatch.setattr("requests.post", stub)
    assert run(config, root, out, execute=True)["calls"] == len(bodies) == 5
    assert run(config, root, out, execute=True)["cache_hits"] == 5
    assert len(bodies) == 5
    for file in (out / "responses").glob("*.json"):
        assert "transient" not in file.read_text()
        assert "placeholder" not in file.read_text()
    row = pq.read_table(out / "generated.parquet").to_pylist()[0]
    assert row["spans"][1]["start"] == PROSE.index("Grandma")


def test_provider_call_budget_and_identity_checks(tmp_path, monkeypatch):
    router = Router(tmp_path, max_calls=1, max_writer_tokens=512)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        router.post([], {})
    router.calls = 1
    monkeypatch.setenv("OPENROUTER_API_KEY", "placeholder")
    with pytest.raises(RuntimeError, match="max_calls"):
        router.post([], {})
    assert writing(reply("ok", WRITER + "-2025-01-03"), WRITER) == ("ok", "accepted")
    assert writing(reply("bad"), WRITER)[0] is None


def test_clause_boundaries_and_human_evidence():
    row = example()
    text = "I read. We write."
    labeler = Labeler()
    assert labeler.label(row, text, [len(text)])[0]["label"] == "AG"
    row.update(
        evidence=[text],
        evidence_ends={"0": [8, len(text)]},
    )
    labels = labeler.label(row, text, [8, len(text)])
    assert [s["label"] for s in labels] == ["H", "H"]
    assert labels[1]["human_witnesses"] == [{"part": 0, "start": 8, "end": len(text)}]
    assert labeler.matcher is None
    row["evidence"][0] += "!"
    with pytest.raises(ValueError, match="partition"):
        labeler.label(row, text, [len(text)])
    for bad in ([], [1, 1, 4], [0, 4], [1], [2, 1, 4], [True, 4], [2, 4.0]):
        with pytest.raises(ValueError):
            intervals(bad, 4)


def test_ambiguous_quotes_use_numeric_anchors():
    text = "You run. You run. You run."
    payload = next(windows(text))[2]
    assert set(payload) == {"window_text", "window_start", "window_stop", "anchors"}
    assert parse_starts(reply('{"starts":["You run"]}'), payload, True, REVIEWER) is None
    assert parse_starts(reply('{"starts":[6,3]}'), payload, False, REVIEWER) is None
    responses = iter([reply('{"starts":["You run"]}'), reply('{"starts":[3,6]}')])
    model = SimpleNamespace(post=lambda ident, body: next(responses))
    assert split_text(model, text, models=[REVIEWER]) == [(0, 9), (9, 18), (18, len(text))]


def test_editor_trim_and_mirror():
    assert decision(PROSE, VOTE) == ("whole", [0, len(PROSE)])
    raw = "Here goes\nA clean reply.\nThe end"
    action, span = decision(raw, dict(VOTE, action="trim", first_line=2, last_line=2))
    assert action == "trim" and raw[slice(*span)] == "A clean reply."
    assert decision(raw, dict(VOTE, action="abstain")) == ("abstain", None)
    assert decision(raw, dict(VOTE, action="other", first_line=2, last_line=2))[1] is None
    req = example()
    req["mirror"] = PROSE
    text, flag, _ = assemble(req, dict(outputs=["parent", PROSE], ends=[len(PROSE)]))
    assert text == PROSE and flag


def test_invalid_configuration_and_held_out_selection(tmp_path):
    cfg, root, out = fixture(tmp_path)
    for settings in (
        {"limit": 0},
        {"request_ids": ["x", "x"]},
        {"reviewers": []},
        {"limit": 1, "request_ids": ["x"]},
        {"models": [WRITER]},
        {"unknown": 1},
    ):
        write_json(cfg, dict(model=WRITER, **settings))
        with pytest.raises(ValueError):
            configuration(cfg)
    write_json(cfg, dict(model=WRITER, tasks=["held-out"]))
    with pytest.raises(ValueError, match="Unknown training"):
        run(cfg, root, out)


@pytest.mark.parametrize("split", ["dev", "test"])
def test_held_out_requests_come_from_originals_only(tmp_path, split):
    cfg, root, out = fixture(tmp_path)
    text = "A writer visiting the coast notices how the tide has changed over time."
    doc = dict(
        document_id="d",
        group_id="g",
        origin="original",
        source_id="local",
        domain="prose",
        split=split,
        role="test" if split == "test" else "reporting",
        added_month="2026-11",
        text=text,
        sha256=digest(text),
        characters=len(text),
    )
    write_parquet(
        root / f"data/{split}-2026-11.parquet",
        [
            doc,
            dict(doc, document_id="e", origin="output"),
            dict(doc, document_id="f", role="calibration"),
        ],
    )
    write_json(cfg, dict(model=WRITER, limit=1))
    key = "derived_topic_mirror/d"
    reply = tmp_path / "response.jsonl"
    reply.write_text(
        json.dumps(dict(request_id=key, outputs=["Birthday", PROSE], ends=[len(PROSE)]))
    )
    args = ["generate", "--benchmark", str(root), "--config", str(cfg), "--output", str(out)]
    main([*args, "--split", split, "--responses", str(reply)])
    request = json.loads((out / "requests.jsonl").read_text())
    assert request["request_id"] == key and text in request["stages"][0]
    assert text not in request["stages"][1]
    (row,) = pq.read_table(out / "generated.parquet").to_pylist()
    assert row["split"] == split and row["group_id"] == "g" and row["text"] == PROSE
    for key in ("e", "f", "absent"):
        write_json(cfg, dict(model=WRITER, request_ids=["derived_topic_mirror/" + key]))
        with pytest.raises(ValueError, match="eligible"):
            run(cfg, root, out, split=split)
    write_json(cfg, dict(model=WRITER, tasks=["continuation"]))
    run(cfg, root, out.parent / "next", split=split)
    request = json.loads((out.parent / "next" / "requests.jsonl").read_text())
    assert request["prefix"].strip() == text and request["unsegmented_evidence"]["0"] == text
    with pytest.raises(SystemExit):
        main([*args, "--split", "train"])


def test_offline_evidence_segmentation_for_an_unannotated_source(tmp_path):
    config, root, out = fixture(tmp_path)
    req = example()
    req["evidence"] = [PROSE, "Another clause"]
    req["sha256"] = request_digest(req)
    write_parquet(root / "requests/train-2026-11.parquet", [req])
    run(config, root, out)
    plan = json.loads((out / "requests.jsonl").read_text())
    assert plan["unsegmented_evidence"] == {"0": PROSE, "1": "Another clause"}
    record = dict(request_id="req_a", outputs=["Topic", PROSE], ends=[len(PROSE)])
    path = tmp_path / "response.jsonl"
    for wrong in [{}, {"0": [1]}, {"0": "invalid"}, {"0": [len(PROSE)], "1": [13]}]:
        path.write_text(json.dumps(dict(record, evidence_ends=wrong)) + "\n")
        with pytest.raises(ValueError):
            run(config, root, out, responses=path)
    path.write_text(
        json.dumps(dict(record, evidence_ends={"0": [52, len(PROSE)], "1": [14]})) + "\n"
    )
    result = run(config, root, out, responses=path)
    assert result["calls"] == 0 and result["retained"] == 1
    data = pq.read_table(out / "generated.parquet").to_pylist()
    assert data[0]["verdict"] == "Human"


def test_multiple_writers_share_requests_and_require_paired_responses(tmp_path):
    cfg, root, out = fixture(tmp_path)
    models = ["local/first", "local/second"]
    write_json(cfg, dict(models=models, request_ids=["req_a"]))
    jobs = run(cfg, root, out)
    assert jobs["jobs"] == 2 and jobs["requests"] == 1 and jobs["calls"] == 0
    responses = tmp_path / "responses.jsonl"
    obj = dict(request_id="req_a", outputs=["Topic", PROSE], ends=[len(PROSE)])
    responses.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="model"):
        run(cfg, root, out, responses=responses)
    responses.write_text(json.dumps(dict(obj, model=models[0])))
    with pytest.raises(ValueError, match="exactly one"):
        run(cfg, root, out, responses=responses)
    responses.write_text("\n".join(json.dumps(dict(obj, model=m)) for m in reversed(models)))
    result = run(cfg, root, out, responses=responses)
    assert result["retained"] == 2 and result["excluded"] == result["calls"] == 0
    rows = pq.read_table(out / "generated.parquet").to_pylist()
    assert [r["generator"] for r in rows] == models
    assert rows[0]["document_id"] != rows[1]["document_id"]
    for bad in ([], "writer", ["a", "a"], ["  "], [None]):
        write_json(cfg, dict(models=bad))
        with pytest.raises(ValueError):
            configuration(cfg)
