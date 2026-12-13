# Evaluate a detector

Use [AnagramBench](data.md#getting-the-data) by itself. Run the commands from
`anagram/`, with the dataset at `../anagram-bench` or pass `--benchmark PATH`.
Give the detector only the text. Keep the gold labels for scoring.

## Score a checkpoint

Use the [Ettin or Qwen environment](training.md#choose-an-environment).
The default checkpoint is `anagram-0.4b`. Pass `--model anagram-0.8b` for
Qwen or `--model PATH` for a local training export.

```sh
anagram evaluate --device cpu --cache ../private/fields \
  --output ../results/report.json --tables ../results/tables
```

Full scoring requires [restored text](data.md#restore-publisher-material).
Use `--available-only` in place of `--cache ../private/fields` to evaluate
only the included text. This changes the source mix and the calibration
population. The report records its scope, benchmark version, manifest hash,
counts and metrics. Compare runs on the same snapshot and scope.

| Version 1.0.0 | Calibration originals | Calibration outputs | Test originals | Test outputs |
| --- | ---: | ---: | ---: | ---: |
| Full | 7,397 | 1,230 | 50,000 | 16,614 |
| Included text | 5,577 | 923 | 38,011 | 13,940 |

A full CPU run can take considerable time. For restartable scoring, write
predictions to your own directory. Repeat the first command after an
interruption. Use a fresh directory for a different model, scope or snapshot.

```sh
anagram score --cache ../private/fields --output ../runs/scores
anagram evaluate --predictions ../runs/scores --model anagram-0.4b \
  --cache ../private/fields --output ../results/report.json
```

## Use your own detector

For external predictions the base package is sufficient. Install it in
a Python 3.12 environment with `python -m pip install -c constraints/base.txt .`.
Write two Parquet files. Row order is arbitrary. IDs must be unique and
match the chosen scope exactly.

| File | Required rows | Columns |
| --- | --- | --- |
| `calibration.parquet` | Original controls or all rows with `role == "calibration"` in dev | `document_id` and `score` |
| `test.parquet` | Every test row in scope | `document_id` and `score`, optionally `verdict` and `sentence_confusion` |

Use a finite numeric score with higher values for more AI involvement.
Include `verdict` for native decisions, using `Human`, `Mixed` or `AI`.
Omit that column for score-only systems. This adapter takes a function that
returns one numeric score for a string.

```python
from pathlib import Path
from anagram.data import examples, write_parquet


def score_my_detector(predict):
    root = Path("../anagram-bench")
    for split, role in [("dev", "calibration"), ("test", "test")]:
        docs = examples(root, split, roles={role}, public_only=True)
        rows = [{"document_id": r["document_id"], "score": float(predict(r["text"]))} for r in docs]
        write_parquet(Path("../runs/mine") / f"{role}.parquet", rows)
```

Call `score_my_detector` with your scoring function, then run

```sh
anagram evaluate --predictions ../runs/mine --model mine --available-only
```

For the full benchmark, replace `public_only=True` with
`cache=Path("../private/fields")` in the adapter and omit `--available-only`.
Document metrics require only the IDs and scores once predictions exist.

## Interpret the metrics

* **False positives** count flags on human originals. **AI recall** and
  **Mixed flagged** use outputs with the respective reference verdict.
  Some outputs have a Human verdict and stay outside the original controls.
  Native flags count Mixed and AI decisions.
* **Calibration** uses only the dev calibration role. At budget `b` the
  cutoff allows at most `floor(b × N)` flags among `N` calibration originals.
  Scores must strictly exceed the cutoff. Ties stay together. A smaller
  budget can reduce recall. The observed test FPR can differ from the budget.
  Set `--budget 0.001` for 0.1%. The default is 1%.
* **Three-way decisions** use the same lower cutoff. When calibration output
  scores are present, the upper cutoff maximizes macro-F1 on those outputs.
  Ties favor the lower candidate. Document macro-F1 covers writer outputs.
  Each of the three classes has equal weight. A class with no gold or
  predicted examples contributes zero.
* **AUROC** compares AI to all Human verdicts. The JSON also gives AUROC
  against originals alone, task and generator breakdowns, and denominators.

## Optional sentence scores

Use the shared [preprocessor](inference.md#which-text-was-assessed) and
[character projection](../src/anagram/attribution.py). On each prepared
passage, count only non-whitespace characters with unambiguous reference
labels. Keep sentences with a strict reference majority. A prediction
without a majority counts as an error.

For every test output, supply `sentence_confusion` as 12 nonnegative integers
in row-major order. Rows are H, AA and AG. Columns are H, AA, AG and no
majority. Use null for originals. The evaluator reconstructs reference
counts per document from the gold spans. Pass `--cache` for restored text
when needed. It pools counts before computing sentence macro-F1.
