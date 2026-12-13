# Generate new examples

The prepared datasets are ready to [train](training.md) and
[evaluate](evaluation.md). Use generation to study a new writer, extend
training or build a separate evaluation set. Run from `anagram/` in the
[Ettin environment](training.md#ettin-on-cpu). Use a private output folder
for each writer and split.

## Try local responses

The first command plans a training request and writes `requests.jsonl`.
The second labels a local response. Neither calls a provider.

```sh
anagram generate --config configs/generator.yaml --output ../runs/writer
anagram generate --config configs/generator.yaml \
  --responses examples/responses.jsonl --output ../runs/writer
```

The plan records the selected input hashes. `generated.parquet` contains
the retained texts, verdicts and labeled spans. `outcomes.json` lists any
exclusions. To try a continuation with human source material, run

```sh
anagram generate --config configs/continuation.yaml \
  --responses examples/continuation.jsonl --output ../runs/continuation
```

Matching runs on CPU by default. The first example with human evidence
may download the pinned MiniLM and SuperPAL weights. Set `HF_HUB_OFFLINE=1`
to use cached models only.

## Select inputs

Set `model` in the [writer config](../configs/generator.yaml). Choose
`request_ids` in a fixed order, or use `limit` and an optional list of
`tasks`. Sampling ranks eligible IDs by SHA-256 of `seed/request_id`.
The defaults are one request, seed zero and `public_only: true`.
Set `public_only: false` and supply `--cache` to include
[restored fields](data.md#restore-publisher-material).

* **Training** uses `anagram-training/requests/` by default. Each input
  supplies the writing task, prompt stages, assembly instructions and
  any human wording available to the writer. The reader substitutes
  `[[anagram:source:0]]` with the first entry in `evidence`, and so on.
  Use `examples(root, "train", table="requests", public_only=True)`
  from `anagram.data` for assembled inputs.
* **Benchmark** uses human originals from `anagram-bench/data/`. Choose
  `--split dev` for development or `--split test` for held-out writing.
  Dev generation excludes selection and calibration rows. Choose
  `derived_topic_mirror` (default), `continuation`, `proofreading`,
  `editorial_comment` or `iterative_revision`. A specific request ID has
  the form `task/document_id`. The [recipes](../src/anagram/generation/benchmark.py)
  construct the prompts from the chosen originals.

```sh
anagram generate --split dev --config configs/benchmark-writer.yaml \
  --responses examples/benchmark.jsonl --output ../runs/bench-dev
```

Keep fresh outputs separate from the maintained snapshot. For an independent
evaluation, choose controls disjoint from the source groups of the new
outputs, keep dev and test separate and use identical IDs across detectors.

## Supply responses from your own writer

Write one JSON object per `request_id` as in
[responses.jsonl](../examples/responses.jsonl).

1. Run `stages` in order. Replace `[[anagram:parent]]` with the previous
   cleaned reply. Save the writing from each reply in `outputs`, in order.
2. Assemble the final reply with the given prefix and suffix and render it
   using `document_text`. Supply `ends` as strictly increasing, exclusive
   clause ends in the rendered text, counting all Unicode code points.
   The last end must equal the length of the text.
3. For each part listed under `unsegmented_evidence`, supply
   `evidence_ends` mapping its key to clause ends in that rendered part.

```python
import json
from pathlib import Path
from anagram.sources.render import document_text

request = json.loads(Path("../runs/writer/requests.jsonl").read_text(encoding="utf-8"))
reply = json.loads(Path("examples/responses.jsonl").read_text(encoding="utf-8"))
assembled = request["prefix"] + reply["outputs"][-1].strip() + request["suffix"]
text = document_text("rendered_prose", assembled)
assert reply["ends"][-1] == len(text)
```

The filter requires at least 50 words of usable prose and rejects substantial
copying in mirror tasks. The [matcher](../src/anagram/generation/clause_matcher.py)
compares each output clause against the human wording available to the
writer. It combines copy detection, character four-gram overlap and
semantic alignment under the [label policy](../src/anagram/generation/policy.json).
The [weighted AI share](inference.md#document-decisions) determines the verdict.

## Extend training

```sh
anagram train --mode smoke --config configs/ettin-400m.yaml \
  --extra ../runs/writer/generated.parquet --output ../runs/extended-check
```

Only outputs tied to training requests can extend training. The trainer
checks group separation and exact text hashes against all splits. It also
checks normalized text and processed passages where text is accessible.
A full run with `--extra` requires all document fields, including test text
for duplicate checks. Test labels stay outside the training path.

## Optional provider calls

`--execute` sends writing and reviewer prompts to OpenRouter and may incur
charges. First inspect the plan and check that sending the selected text is
permitted. Set `model` and `reviewers` to supported provider/model IDs.
Supply `OPENROUTER_API_KEY` through the environment. The writer sees each
stage in turn. Reviewers see source material and replies for editing and
clause segmentation. The default `max_calls` is 12 uncached calls per
invocation and `max_writer_tokens` is 4,096 per attempt. Repeating a run
reuses cached responses and starts a new call allowance. Keep all outputs
private.
