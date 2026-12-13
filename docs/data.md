# Data and restoration

## Getting the data

Run from `anagram/`. If you already have local checkouts, skip the downloads.
Use a separate environment for Hugging Face Datasets because the Ettin
dependencies use a different Hub version. Check access terms first.

```sh
python3.12 -m venv .venv-data
.venv-data/bin/python -m pip install -c constraints/datasets.txt datasets==5.1.0
.venv-data/bin/hf download CoderBak/anagram-bench --repo-type dataset \
  --local-dir ../anagram-bench
```

For training, also download the training dataset. The optional `requests/`
directory is used only for generating or adding new training examples and
for checking the complete dataset with `anagram verify`. You can omit it
for standard training by adding `--exclude 'requests/*'`.

```sh
.venv-data/bin/hf download CoderBak/anagram-training --repo-type dataset \
  --local-dir ../anagram-training
```

For gated data, request access and authenticate with the Hub first. Pin each
snapshot with `--revision COMMIT` and keep separate directories for different
versions. AnagramBench can update independently of training. Retain the dev
revision used for selection and calibration when comparing checkpoints.

## Read the documents

The default Hugging Face configuration in each dataset contains only the
labeled documents in `data/`. The Python package can also read the Parquet
shards directly. Activate the [package environment](../README.md) first.

```python
from pathlib import Path
from anagram.data import examples

row = next(examples(Path("../anagram-bench"), "test", public_only=True))
print(row["document_id"], row["verdict"], row["origin"])
for span in row["spans"][:3]:
    print(span["label"], row["text"][span["start"] : span["end"]])
```

Use `document_id` for joins and `group_id` to keep related writing together.
`origin` distinguishes human originals and writer outputs. `verdict` is the
document label. `spans` use half-open character ranges in Unicode code points.
The [label definitions](inference.md#document-decisions) apply to both datasets.
Match `source_records` to `record_key` in `sources/records.parquet` and see
`sources/catalog.csv` and `LICENSE.md` for credits and terms.

If `text` is null, the row requires publisher material. The `template` contains
references to source fields. Never feed those placeholders to a detector.
`public_only=True` selects rows whose text is included. For all documents,
replace it with `cache=Path("../private/fields")` after restoration.
The reader verifies assembled text lengths and SHA-256 digests.

## Restore publisher material

Each `sources/restoration/files.csv` lists the required filenames and editions.
Obtain authorized copies locally and place them directly in `../raw/`.
Keep the raw data and restored text outside the repositories.

For the full benchmark alone, run

```sh
anagram restore --benchmark ../anagram-bench --raw ../raw \
  --cache ../private/fields --require-complete
anagram verify --benchmark ../anagram-bench --cache ../private/fields --require-complete
```

For training and evaluation together, restore the document fields in both
repositories. Use the same private cache. Repeated runs add missing fields.

```sh
anagram restore --documents-only --raw ../raw --cache ../private/fields --require-complete
anagram verify --cache ../private/fields --deep --workers 4
```

Omit `--documents-only` to include fields used only by training requests.
`verify --require-complete` checks every field in the selected datasets.
Without `--require-complete` the tools report partial coverage. Use
`--source ID` to limit restoration to one publisher. Restoration reads
local files by default. An explicit `--fetch` permits HTTPS downloads of
missing files. Check access and space first. Some archives are tens of GB
and some publishers require a login.

### Publisher formats

| Source | Expected input |
| --- | --- |
| AESLC | `aeslc.tar.gz` from the listed commit |
| Amazon Reviews 2018 | `All_Amazon_Review.json.gz` |
| Amazon Reviews 2023 | One pinned `.jsonl` per category |
| CEECES | `CEECES-1.zip` and `CEECES-2.zip` with TEI letters |
| CoAuthor | `coauthor.zip` with session events |
| EditLens | `editlens.pdf` and Poppler’s `pdftotext` on PATH for training prompts |
| Food.com | `food.zip` or the extracted `RAW_recipes.csv` and `RAW_interactions.csv` |
| Google Local | The listed state-level `review-*.json.gz` files |
| OpenStax | Individual CNXML modules named as listed. See `sources/openstax.csv` |
| PELIC | The named `answer.csv` edition |
| Scruples | `anecdotes.tar.gz` with the three JSONL files |

For indexed review archives, `--review-index PATH` accepts a local Parquet
file with `file`, one-based `line` and `body` from the original review.
Use Amazon 2018 `reviewText` or Amazon 2023 and Google Local `text`. Include
`owner` for Google Local `resp.text` when needed. The matching locators are
in `sources/restoration/fields.parquet`.

## Check integrity

`anagram verify` checks file digests, source credits, split membership,
labels, spans and available text. `--deep` computes normalized text and
passage hashes in memory. For a whole-document comparison, add
`--near-duplicates` with the Ettin, Qwen or `overlap` extra and all document
fields restored. It checks cross-split pairs at a Jaccard similarity of at
least 0.80 on sets of five consecutive words. Short shared excerpts can
still occur.
