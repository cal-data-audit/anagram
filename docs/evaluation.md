# Evaluate a detector

[Download AnagramBench](data.md#getting-the-data) to `../anagram-bench`.
From `anagram/`, [score a checkpoint](#score-a-checkpoint) or
[evaluate your own predictions](#use-your-own-detector).

## Score a checkpoint

In the [Ettin environment](../README.md#install-options), save the scores
and generate a report.

```sh
anagram score --output ../runs/scores
anagram evaluate --predictions ../runs/scores --model anagram-0.4b \
  --output ../results/report.json --tables ../results/tables
```

Repeat `anagram score` to resume an interrupted run. The evaluator prints
a summary and writes detailed results to `report.json` and CSV files in `tables/`.

For Qwen, switch to the Qwen environment and use `--model anagram-0.8b`
in both commands. Use a fresh scores directory for each model and revision.

For a single run without saving predictions, use
`anagram evaluate --output ../results/report.json`.

## Use your own detector

Install the base package with `python -m pip install .`. Give your detector
only the document text. Higher scores should indicate more AI involvement.
Save two Parquet files with one row per `document_id` and a finite numeric
`score`. Row order is arbitrary.

| File | Rows to score in `2026-11` |
| --- | --- |
| `calibration.parquet` | All 8,627 dev rows with `role == "calibration"`, or just the 7,397 human originals among them |
| `test.parquet` | All 66,614 test documents |

Scoring all calibration rows lets the evaluator fit three-way verdicts.
To report your detector's own verdicts too, add a `verdict` column to
`test.parquet` with values `Human`, `Mixed` or `AI`.

To create the files from Python, replace the first import with your
scoring function.

```python
from my_detector import predict
from pathlib import Path
from anagram.data import examples, write_parquet

root = Path("../anagram-bench")
output = Path("../runs/mine")
for split, role in [("dev", "calibration"), ("test", "test")]:
    rows = []
    for doc in examples(root, split, roles={role}):
        score = float(predict(doc["text"]))
        rows.append({"document_id": doc["document_id"], "score": score})
    write_parquet(output / f"{role}.parquet", rows)
```

Once both files are in `../runs/mine`, run

```sh
anagram evaluate --predictions ../runs/mine --model mine
```

## Interpret the metrics

**Native** counts the detector’s Mixed and AI verdicts as flags.
**Dev cutoff** flags scores strictly above a threshold fitted on human
originals in the calibration split. Tied scores stay together.

| Column | Question it answers |
| --- | --- |
| Test FPR | What fraction of human originals did the detector flag by mistake? |
| Mixed flagged | What fraction of outputs labeled Mixed did it flag? |
| AI recall | What fraction of outputs labeled AI did it flag? |

The false positive budget sets a limit on the 7,397 calibration originals.
The test rate can differ. For example, tightening the budget for Ettin 0.4B
on `2026-11` reduced false positives and recall.

| Budget on `anagram evaluate` | Max. calibration flags | Test FPR | Mixed flagged | AI recall |
| --- | ---: | ---: | ---: | ---: |
| `--budget 0.01` (default) | 73 | 0.54% | 90.13% | 99.90% |
| `--budget 0.001` | 7 | 0.04% | 30.62% | 97.76% |

Compare detectors at the same budget and dataset revision.

* **Macro-F1** gives equal weight to Human, Mixed and AI on writer outputs.
  Some outputs are labeled Human. Only originals count toward the false
  positive rate. A class absent from both labels and predictions scores zero.
* **Fitted document** uses the dev cutoff to separate Human from the other
  verdicts. The upper cutoff separates Mixed from AI and maximizes macro-F1
  on calibration outputs. Ties favor the lower cutoff.
* **AUROC** measures how often an AI document scores above a Human document,
  with half credit for ties. The JSON also reports AUROC against originals
  alone and results by task and generator.

## Optional sentence scores

Use the [preprocessor](inference.md#which-text-was-assessed) and
[character projection](../src/anagram/attribution.py). Count non-whitespace
characters with unambiguous reference labels. Keep sentences where one
reference label has a strict majority. A prediction without a majority
counts as an error.

In `test.parquet`, set `sentence_confusion` to null for originals.
For each writer output, flatten a 3 × 4 table into 12 nonnegative integers,
one row at a time. Rows are the reference labels H, AA and AG. Columns are
the predicted labels H, AA, AG and no majority. The evaluator checks the
row totals against the reference spans and pools counts for sentence macro-F1.
