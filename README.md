# Anagram

Anagram labels English prose as **human**, **AI-assisted** or **AI-generated**
and combines those spans into a document verdict. See the
[research report](https://anagram.cal-data-audit.org/) for the methods and results.

| Goal | What to get |
| --- | --- |
| [Detect authorship](docs/inference.md) | This package and a [checkpoint](https://huggingface.co/CoderBak/anagram-detectors) |
| [Evaluate a detector](docs/evaluation.md) | [AnagramBench](https://huggingface.co/datasets/CoderBak/anagram-bench) |
| [Train a detector](docs/training.md) | [Training data](https://huggingface.co/datasets/CoderBak/anagram-training) and the matching benchmark development split |
| [Generate new examples](docs/generation.md) | Training requests or benchmark originals, depending on the split |

The [source corpus](https://huggingface.co/datasets/CoderBak/anagram-corpus)
is available separately for research. Training and evaluation start from the
prepared datasets. Neither requires generating new text.

## Try the smaller detector

From this checkout, use Python 3.12 on Linux. The first run retrieves the
pinned Ettin checkpoint and English language model. Inference runs locally.

```sh
python3.12 -m venv .venv-ettin
. .venv-ettin/bin/activate
python -m pip install -c constraints/ettin.txt '.[ettin]'
anagram detect examples/input.txt --device cpu
```

## Evaluate locally

[Download the benchmark](docs/data.md#getting-the-data) to `../anagram-bench`.
To score the text included directly in the download, run

```sh
anagram evaluate --available-only --device cpu --output ../results/subset.json
```

This subset covers 51,951 of 66,614 test documents in version 1.0.0.
For full coverage, [restore publisher material](docs/data.md#restore-publisher-material)
and run `anagram evaluate --cache ../private/fields`. Both commands compute
predictions locally. The [evaluation guide](docs/evaluation.md) covers
resumable runs, threshold selection and scores from your own detector.

## Train locally

Place `anagram-training` beside `anagram-bench`. Check the entire training and
export pipeline on a small CPU sample.

```sh
anagram train --mode smoke --config configs/ettin-400m.yaml --output ../runs/check
anagram detect examples/input.txt --model ../runs/check/model
```

Use the [training guide](docs/training.md) for full training and Qwen setup.
To run the tests, add the `test` extra when installing and run `python -m pytest`.
Tests that use the prepared datasets run when the sibling directories exist.

## Interpretation and reuse

The AI share estimates the fraction of text attributed to AI. It cannot
establish whether a person used an AI tool. Edited writing, unfamiliar
domains and new generators can all lead to mistakes. Never rely on a
detector alone for consequential decisions.

The [MIT license](LICENSE) covers the code. See the
[third-party notices](THIRD_PARTY_NOTICES.md). Weights and datasets carry
their own terms. Check the credits and `LICENSE.md` in each dataset.
