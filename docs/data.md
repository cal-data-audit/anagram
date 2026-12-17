# Download the datasets

To [evaluate a detector](evaluation.md), download the benchmark.
To [train a detector](training.md), download both datasets for the same month.
You can [score your own files](inference.md) without either dataset.

## Getting the data

Run these commands from `anagram/`. The [model installs](../README.md#install-options)
include `hf`. For the base package, add it with `python -m pip install huggingface-hub`.

**[AnagramBench](https://huggingface.co/datasets/cal-data-audit/anagram-bench)** includes the development and test splits.

```sh
hf download cal-data-audit/anagram-bench --repo-type dataset \
  --revision 2026-11 --local-dir ../anagram-bench
```

**[Anagram Training](https://huggingface.co/datasets/cal-data-audit/anagram-training)** includes labeled documents and optional writing requests.

```sh
hf download cal-data-audit/anagram-training --repo-type dataset \
  --revision 2026-11 --local-dir ../anagram-training
```

The commands create this layout.

```text
anagram/             Run commands here
anagram-bench/       Development and test documents
anagram-training/    Training documents and optional writing requests
```

If you keep the datasets elsewhere, pass `--benchmark PATH` and
`--training PATH`. For standard training you can skip prompts by adding
`--exclude 'requests/*'` to the training download. Keep them for generation,
training with extra examples or full verification.

## Choose a revision

| Split at `2026-11` | Human originals | Model outputs | Total |
| --- | ---: | ---: | ---: |
| train | 15,576 | 45,814 | 61,390 |
| dev | 25,000 | 8,361 | 33,361 |
| test | 50,000 | 16,614 | 66,614 |

The [research report](https://anagram.cal-data-audit.org/) uses `2026-11`.
For another month, change `--revision` and download into fresh directories.
Each release adds to train and test, keeping dev fixed. Use `added_month`
to find new rows.

## Verify local files

| What to check | Command |
| --- | --- |
| Benchmark only | `anagram verify --benchmark ../anagram-bench` |
| Both datasets and overlap between splits | `anagram verify` |
| Also check for similar passages and five-word sequences | `anagram verify --deep --near-duplicates --workers 4` |

Verification checks the files, counts, text, labels and credits. The last
command requires a model environment or the `overlap` extra.

## Read a document

```python
from anagram.data import examples

row = next(examples("../anagram-bench", "test"))
print(row["document_id"], row["verdict"], row["origin"])
for span in row["spans"][:3]:
    print(span["label"], row["text"][span["start"] : span["end"]])
```

Each [label](inference.md#document-decisions) covers the text from `start`
up to but excluding `end`. Join scores by `document_id`. Use `group_id` to
keep related documents together and `origin` to distinguish originals
from writer outputs.

## Find source credits

Match each entry in `source_records` to `record_key` in `sources/records.parquet`.
The primary source is `source_id`. For model outputs, `prompt_source`
identifies the writing instructions. Each dataset lists its source terms
in `LICENSE.md` and `sources/catalog.csv`.

If `record_id` is missing, match the [corpus](https://huggingface.co/datasets/cal-data-audit/anagram-corpus)
record using `source_id` and `record_sha256`. The latter hashes the UTF-8
bytes of the record ID. The document’s `sha256` checks the text itself.
