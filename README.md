# Anagram

Anagram labels passages of English prose as human, AI-assisted or AI-generated.
It gives each document a **Human**, **Mixed** or **AI** verdict.

[Research report](https://anagram.cal-data-audit.org/) ·
[Models](https://huggingface.co/cal-data-audit/anagram-detector) ·
[Training data](https://huggingface.co/datasets/cal-data-audit/anagram-training) ·
[Benchmark](https://huggingface.co/datasets/cal-data-audit/anagram-bench) ·
[Source corpus](https://huggingface.co/datasets/cal-data-audit/anagram-corpus)

## Try it on CPU

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) and run
the commands below. uv downloads Python if needed.

```sh
git clone https://github.com/cal-data-audit/anagram.git
cd anagram
uv venv --python 3.12
. .venv/bin/activate  # Windows PowerShell: .venv\Scripts\activate
uv pip install --torch-backend cpu '.[ettin]'
anagram detect examples/input.txt
```

The first run downloads Ettin 0.4B and a language identification model.
Anagram scores the text locally. The sample result includes these fields.

```json
{"status": "ready", "verdict": "AI", "ai_share": 1.0}
```

An [AI share](docs/inference.md#document-decisions) of 1.0 means the model
labeled all assessed text as AI-generated. To try your own file, replace
`examples/input.txt` with a UTF-8 file containing at least 50 words of English prose.

## Guides

* [Score a document](docs/inference.md) and highlight passages.
* [Evaluate a detector](docs/evaluation.md) on AnagramBench using Anagram or your own predictions.
* [Train Ettin or Qwen](docs/training.md) starting with a small CPU run.
* [Generate examples](docs/generation.md) with your own writing models.

The [monthly datasets](docs/data.md) include full texts and labels.
Use `2026-11` for the research snapshot. The source corpus and generation
tools are optional.

## Install options

Run commands from `anagram/` with the environment active. Ettin and Qwen
require different Transformers versions, so use separate environments.

| Task | Install |
| --- | --- |
| Read data, verify files or evaluate saved scores | `uv pip install .` |
| Ettin 0.4B on CPU | `uv pip install --torch-backend cpu '.[ettin]'` |
| Ettin 0.4B on CUDA | `uv pip install '.[ettin]'` |
| Qwen 0.8B on CPU | `uv pip install --torch-backend cpu '.[qwen-cpu]'` |
| Qwen 0.8B on CUDA | `uv pip install '.[qwen]'` |
| Generation only | `uv pip install '.[generation]'` |
| Near-duplicate checks only | `uv pip install '.[overlap]'` |

If you already have Python 3.11 or 3.12, you can also use
`python3 -m venv .venv`, activate it and run `python -m pip install '.[ettin]'`.

For tests, run `uv pip install '.[test]'` and `python -m pytest`.
Dataset tests use the [local downloads](docs/data.md#getting-the-data).

## License

The code uses the [MIT license](LICENSE). See the [third-party notices](THIRD_PARTY_NOTICES.md).
Models and datasets have separate terms on Hugging Face.
