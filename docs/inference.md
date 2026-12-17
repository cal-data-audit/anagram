# Score a document

After the [CPU setup](../README.md#try-it-on-cpu), use `--output` to save
the full result, including the assessed text.

```sh
anagram detect examples/input.txt --output ../results/example.json
```

To read from standard input, use `anagram detect - < examples/input.txt`.

| Detector | What to pass to `anagram detect` |
| --- | --- |
| Ettin 0.4B | The default, so you can omit `--model` |
| Qwen 0.8B | `--model anagram-0.8b` in the [Qwen environment](../README.md#install-options) |
| [Your trained model](training.md) | The exported directory, such as `--model ../runs/ettin/model` |

## Which text was assessed?

If `verdict` is `null`, check `status` to see why the detector skipped the text.

| Status | Meaning |
| --- | --- |
| `ready` | The detector assessed the normalized prose. |
| `adjusted` | Some text was excluded. Inspect `coverage`, `findings` and `passages`. |
| `not_applicable` | Try a continuous passage of at least 50 words of English prose. |
| `unsupported_language` | The language check found mixed, uncertain or non-English text. |

Anagram accepts plain text or Markdown up to one million Unicode characters.
It normalizes spaces and removes unsupported or repeated blocks. Each
remaining passage needs at least 50 words. To see how much of your input
was assessed, check `coverage.retained_fraction`. This excludes whitespace.

## Document decisions

| Segment | Meaning | Weight |
| --- | --- | ---: |
| H | Human | 0 |
| AA | AI-assisted | 0.5 |
| AG | AI-generated | 1 |

Anagram calculates the AI share from `character_counts`, including spaces.

```text
ai_share = (AG + 0.5 × AA) / (H + AA + AG)
```

A share of 10% or less gives **Human**, 80% or more gives **AI**, and
anything between gives **Mixed**. For example, if 82 of 100 characters
are H and 18 are AA, the AI share is 9% and the verdict is Human.
The share measures the text the model labeled. It cannot establish authorship.

See [how thresholds affect false positives and recall](evaluation.md#interpret-the-metrics).

## Highlight the original text

Use `source_ranges` to highlight the words in your input file. Read it as
bytes first to preserve line endings. You can reuse `model` for more files.

```python
from pathlib import Path
from anagram.detector.checkpoints import load_model
from anagram.detector.inference import detect

model = load_model("anagram-0.4b", device="cpu")
text = Path("examples/input.txt").read_bytes().decode("utf-8")
result = detect(model, text)
print(result["status"], result["verdict"], result["ai_share"])
for passage in result["passages"]:
    for segment in passage["segments"]:
        for start, end in segment["source_ranges"]:
            print(segment["label"], start, end, text[start:end])
```

Offsets count Unicode code points and exclude the end. A segment's
`start` and `end` index `passage["text"]`. Its `source_ranges` index
the original input. Highlight each range separately, since Markdown
removal may leave gaps. Inserted characters can have no source range.
Convert offsets for displays that use UTF-16 code units.

## Run offline

The first run downloads the [checkpoint](https://huggingface.co/cal-data-audit/anagram-detector)
and [fastText language model](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin).
Anagram stores the language model at `~/.cache/anagram/lid.176.bin`. Set
`ANAGRAM_LID_MODEL` to reuse an existing file. Once both models are cached, set `HF_HUB_OFFLINE=1`
to disable downloads.

The language check samples up to five windows. English needs at least half
the votes with no conflicting non-English vote. For previously screened
English text, use `--assume-english` or `detect(model, text, assume_english=True)`.
