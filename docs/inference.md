# Detect authorship in English prose

Activate the matching [model environment](training.md#choose-an-environment).
You only need the package and a checkpoint for inference. Use a UTF-8 file
or `-` for standard input.

```sh
anagram detect examples/input.txt --model anagram-0.4b --device cpu \
  --output ../results/example-detection.json
anagram detect - --device cpu < examples/input.txt
```

For Qwen, activate the Qwen environment and pass `--model anagram-0.8b`.
A local training export, for example `--model ../runs/qwen/model`, works
in the same way. The short model names retrieve pinned weights from
[CoderBak/anagram-detectors](https://huggingface.co/CoderBak/anagram-detectors).
After caching the snapshot you can set `HF_HUB_OFFLINE=1`. Inference runs
locally. The output JSON includes the assessed text, so handle it accordingly.

## Python and original offsets

Reuse the model for a collection of documents. Read the original bytes to
keep line endings intact when slicing source ranges.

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
        a, b = segment["start"], segment["end"]
        print(segment["label"], passage["text"][a:b])
        for lo, hi in segment["source_ranges"]:
            print(lo, hi, text[lo:hi])
```

All offsets count Unicode code points and use half-open ranges.
`start` and `end` refer to the **prepared passage**. `source_ranges` are
positions in the **original input**. One prediction can refer to several
original ranges after removing Markdown or normalizing whitespace. Highlight
each range separately. A character inserted during normalization may have no
source range. Convert offsets when a display layer counts UTF-16 code units.

## Language check

For new input, `detect` checks the retained prose with fastText before
running the detector. It samples up to five windows. English must receive
at least half the votes with no conflicting non-English vote. If there
is no clear English decision, the result has a null verdict.

The first eligible input downloads
[fastText lid.176.bin](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin)
to `~/.cache/anagram/lid.176.bin`. To use an existing file set
`ANAGRAM_LID_MODEL` to its path. The loader verifies the
[expected SHA-256](../src/anagram/detector/language.py). `HF_HUB_OFFLINE=1`
disables automatic retrieval of both language and detector files.
For previously screened English material only, use `--assume-english`
or `detect(model, text, assume_english=True)` to skip the check. The
benchmark scorer uses its frozen eligibility list directly.

## Which text was assessed?

Preprocessor 0.4.0 accepts plain text or Markdown up to one million code
points. It normalizes whitespace, removes unsupported material and duplicate
blocks, and treats passages separated by exclusions independently. Each
retained passage needs at least 50 words. The preprocessor can decline
mostly unsupported content or excessively repetitive documents.

| `status` | How to read the result |
| --- | --- |
| `ready` | The normalized prose was assessed. |
| `adjusted` | Some material was excluded. Inspect the retained passages and coverage. |
| `not_applicable` | No suitable passage was assessed. Verdict and AI share are null. |
| `unsupported_language` | The language check returned mixed, uncertain or non-English. Verdict and AI share are null. |

`coverage` counts represented non-whitespace code points in the original
text. Inspect the preprocessor directly for reasons and source mappings.
This step works in the base environment.

```python
from pathlib import Path
from anagram.preprocessing import Preprocessor

text = Path("examples/input.txt").read_bytes().decode("utf-8")
prepared = Preprocessor()(text)
print(prepared["coverage"], prepared["findings"])
```

## Document decisions

The detector averages predictions over overlapping windows, decodes
a three-state sequence, votes by token within sentences and merges short
runs. A token’s label extends to the next token start, including intervening
whitespace. `character_counts` uses the prepared passages, including spaces.

| Label | Interpretation | AI weight |
| --- | --- | ---: |
| H | Human wording | 0 |
| AA | AI-assisted wording | 0.5 |
| AG | AI-generated wording | 1 |

Compute `ai_share = (AG + 0.5 * AA) / (H + AA + AG)` from these counts.
A share at or below 0.10 gives **Human**. A share at or above 0.80 gives
**AI**. The interval between them gives **Mixed**. For example, 82% H and
18% AA gives 9% weighted AI share and a Human verdict. The share describes
the text attributed to each class. It cannot establish who wrote a passage,
how they composed it or whether they used a particular tool.

The [benchmark](evaluation.md) also reports binary flags at development-fitted
cutoffs. Those cutoffs leave the native three-way verdict unchanged.
