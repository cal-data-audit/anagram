# Generate new examples

Use this guide to try new writing models or extend your training set.
The [monthly datasets](data.md) already include generated examples.

## Try local responses

[Install Ettin or the generation tools](../README.md#install-options) and
[download the training data](data.md#getting-the-data) including `requests/`.
The included examples work without an API key.

**1. Prepare the request.** From `anagram/`, run

```sh
anagram generate --config examples/training.yaml --output ../runs/writer
```

Open `../runs/writer/requests.jsonl` to see what the writer receives.

**2. Label the saved response.** Use the same output folder to match it
to the request.

```sh
anagram generate --config examples/training.yaml \
  --responses examples/training.jsonl --output ../runs/writer
```

Expect `"calls": 0` and `"retained": 1`. The labeled document is in
`../runs/writer/generated.parquet`. Check `outcomes.json` for exclusions.

## Try another task

**Continue a human passage.** Matching may download MiniLM and SuperPAL
on first use. Set `HF_HUB_OFFLINE=1` to use cached models only.

```sh
anagram generate --config examples/continuation.yaml \
  --responses examples/continuation.jsonl --output ../runs/continuation
```

**Create a separate evaluation example.** This command takes a human
original from the [benchmark](data.md#getting-the-data) development split.

```sh
anagram generate --split dev --config examples/benchmark.yaml \
  --responses examples/benchmark.jsonl --output ../runs/bench-dev
```

For a custom benchmark, choose human controls from different source groups
than the generated examples. Keep dev and test separate and score the same
IDs across detectors.

## Choose writers and inputs

Use `model` for one writer or `models` for several. Save this example
as `../writers.yaml` to give two writers the same ten training requests.

```yaml
models:
  - example/writer-a
  - example/writer-b
reviewers:
  - anthropic/claude-haiku-5.5
limit: 10
seed: 202612
max_calls: 100
```

```sh
anagram generate --config ../writers.yaml --output ../runs/comparison
```

Choose `request_ids` for an exact list, or sample with `limit`, `seed`
and optional `tasks`. By default the program selects one request with seed zero.

* **Train** uses prepared prompts, assembly instructions and human source text.
* **Dev and test** use [recipes](../src/anagram/generation/benchmark.py)
  with IDs of the form `task/document_id`. Dev excludes selection and
  calibration rows. Tasks include `derived_topic_mirror` (default),
  `continuation`, `proofreading`, `editorial_comment` and `iterative_revision`.

## Supply your own responses

Write one JSON object per writer and `request_id`, one per line.
For multiple writers, include the matching `model` ID on every line.
Follow the [training](../examples/training.jsonl) or
[continuation](../examples/continuation.jsonl) example.

1. Run `stages` in order. Replace `[[anagram:parent]]` with the previous
   cleaned reply. Save the cleaned replies in `outputs` in order.
2. Join the prefix, final reply and suffix. Render the result with
   `anagram.generation.render.document_text`. Save the end of each clause
   in `ends`. Count Unicode characters up to but excluding the next clause.
   Positions must increase and the last must equal the rendered length.
3. For every `unsegmented_evidence` key, provide `evidence_ends` with
   clause ends for that rendered part.

Pass the file with `--responses` as in step 2. The filter requires at least
50 words of usable prose and rejects substantial copying on mirror tasks.
The [matcher](../src/anagram/generation/clause_matcher.py) compares each
clause with the human source text. The [label policy](../src/anagram/generation/policy.json)
assigns spans that determine the [verdict](inference.md#document-decisions).

## Call a provider

Only `--execute` sends requests to OpenRouter. Calls may cost money.

1. Replace the example model IDs with supported IDs and generate a plan.
2. Check which texts and replies the writers and reviewers will receive.
3. Set `OPENROUTER_API_KEY` in your environment and repeat the command with `--execute`.

Reviewers run in the listed order. Writers and reviewers share `max_calls`
(default 12 uncached calls per run). The default `max_writer_tokens` is
4,096 per attempt. Each run reuses cached replies and resets the call limit.

## Extend training

With both datasets and the Ettin environment, try the labeled document
from step 2 in a small [training run](training.md).

```sh
anagram train --mode smoke --config configs/ettin-400m.yaml \
  --extra ../runs/writer/generated.parquet --output ../runs/extended-check
```

The trainer accepts only outputs tied to training requests. It checks
source groups, exact text, normalized text and prepared passages for
overlap across splits.
