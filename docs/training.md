# Train an Anagram detector

Each run prepares supervised tokens, fits the detector, selects a checkpoint
on development data, and fits a three-state decoder on a separate development
subset. The exported `model/` directory works with `anagram detect` and
`anagram evaluate`. Pair the labeled training data with the matching
benchmark revision for selection and calibration. You can skip generation
and the original corpus.

## Choose an environment

The tested platform is Linux x86-64 with Python 3.12. Use one virtual
environment per architecture. Ettin uses Transformers 4.57.6 and the
generation matcher works in that environment. Qwen uses Transformers 5.19.0.
The constraints files pin the tested dependencies. PyTorch and the model
caches can require several GB even for a small run.

### Ettin on CPU

```sh
python3.12 -m venv .venv-ettin
. .venv-ettin/bin/activate
python -m pip install -c constraints/ettin.txt '.[ettin,test]'
anagram train --device cpu --mode smoke --config configs/ettin-400m.yaml \
  --output ../runs/ettin-check --workers 2
anagram detect examples/input.txt --device cpu --model ../runs/ettin-check/model
```

### Qwen on CPU

```sh
python3.12 -m venv .venv-qwen
. .venv-qwen/bin/activate
python -m pip install -c constraints/qwen-cpu.txt '.[qwen-cpu,test]'
anagram train --device cpu --mode smoke --config configs/qwen-0.8b.yaml \
  --output ../runs/qwen-check --workers 2
anagram detect examples/input.txt --device cpu --model ../runs/qwen-check/model
```

The first training call retrieves the pinned base snapshot unless already
cached. Set `HF_HUB_OFFLINE=1` when all required files are in your local
Hugging Face cache. The trainer reads both dataset repositories. Use
`--training` and `--benchmark` to change their paths.

## Modes and inputs

| `--mode` | Train | Selection | Calibration | Intended use |
| --- | ---: | ---: | ---: | --- |
| `smoke` | 32 | 16 | 32 | Check the complete workflow on directly included examples |
| `available` | 50,386 | 1,099 | 6,500 | Train on the included subset using the full schedule |
| `full` (default) | 61,390 | 1,435 | 8,627 | Reproduce the recipe after [restoration](data.md) |

Smoke mode uses equal numbers from original controls and the three verdicts
among outputs. It uses batches of eight, microbatches of two, and one epoch
per stage. The resulting checkpoint only tests the pipeline. The available
subset changes the source mix. Report its use explicitly. Counts above
exclude any additional documents passed with `--extra`.

### Check the full inputs before training

```sh
anagram train --prepare-only --config configs/ettin-400m.yaml \
  --cache ../private/fields --output ../runs/ettin --workers 4
```

`--prepare-only` builds the token cache on CPU with the pinned tokenizer.
It prints counts and writes `tokens.json`. Use `configs/qwen-0.8b.yaml`
and a separate output directory for Qwen.

### Full runs

A CPU can run the recipes in float32. For mixed-precision
training, choose a CUDA device with bfloat16 support. The full Ettin run updates
the encoder weights. Qwen uses low-rank adapters. For CUDA Qwen install
`python -m pip install -c constraints/qwen.txt '.[qwen,test]'` in its own
environment to include Flash Linear Attention.

Run the command corresponding to the active environment. Training defaults
to CPU. For CUDA, explicitly replace `--device cpu` with `--device cuda:0`.

```sh
anagram train --config configs/ettin-400m.yaml --device cpu \
  --cache ../private/fields --output ../runs/ettin
```

```sh
anagram train --config configs/qwen-0.8b.yaml --device cpu \
  --cache ../private/fields --output ../runs/qwen
```

Use the same arguments to resume a run. A run records its input digests,
recipe, software versions and device type. Preparation alone does not bind
the optimizer to a device. Choose a new folder after changing training
settings or source files. Keep the following outputs private, particularly
token caches that can contain publisher text.

| Path | Purpose |
| --- | --- |
| `run.json`, `tokens.json` | Run identity and input statistics |
| `tokens/` | Prepared passages, targets and crop schedule |
| `state/` | Selection and restart state. Full Ettin saves at epoch boundaries. Qwen saves every 100 updates and at epoch boundaries. |
| `calibration.json` | Calibration token counts, smoothing score and human prior |
| `model/` | Backbone, tokenizer, prediction heads, metadata and fitted `crf.json` |

## Recipe details

Both models use [the same preprocessing](inference.md) and 512-token
windows with stride 256. A final window ends at the last token. Special,
blank, ambiguous and class-crossing tokens receive no token loss. A token
owns characters up to the next token start for the character-mass target.
Three cross-entropy losses are each normalized over their valid targets
in the full optimizer batch. The shared targets are

* H, AA or AG for each supervised token.
* One of 15 buckets for the weighted AI fraction of the window, rounded
  after multiplying that fraction by 14.
* A binary mixing indicator. It is positive when more than 15% of
  supervised tokens lie outside the largest class.

Both recipes use AdamW, gradient clipping at norm 1, batch size 32 and seed
20261119. The same role-specific selection split is used for all stages.
Selection measures pooled token macro-F1 before decoder fitting.

**[Ettin-400M](../configs/ettin-400m.yaml)** starts from
`jhu-clsp/ettin-encoder-400m`. Train all windows in a seeded shuffle.
The encoder learning rate is 3e-5 and the heads use five times that rate.
After 8% warmup the rate follows a cosine schedule with a six-epoch
horizon and a floor of 10%. The horizon sets the rate curve. Training
continues until the last two epochs fail to improve the earlier best by
0.001. Restore the best encoder and run two crop epochs with a 3e-6
backbone rate. The parent checkpoint remains eligible during crop selection.

**[Qwen-0.8B](../configs/qwen-0.8b.yaml)** uses the text backbone of
`Qwen/Qwen3.5-0.8B-Base`. First train the segment head with rank-16
LoRA for one epoch. Merge the adapter and fit a new rank-16 adapter with
all three heads for up to three epochs, rotating one window per passage.
Repeat2 places two copies of the tokens next to one another before right
padding. The second copy supplies token logits, so even its first token
has seen the whole passage. The final hidden state supplies the segment
and mixing logits. The adapter rate is 1e-4 and the head rate is three times
that. Warmup takes 4% of each schedule. Merge the selected adapter and fit
rank-8 LoRA for two crop epochs at 2e-5. Export the selected merged backbone.

**Boundary crops.** Preparation generates up to three sentence-aligned
views around a change of authorship. Training documents and earlier crops
take precedence in duplicate checks. The trainer uses the dataset order
to break ties independently of the worker count. The crop stage uses seed
81377 and one visit per parent per epoch. Each row’s `crop_seed` rotates
the parent and its ranked views.
A view must preserve the two boundary classes after tokenization. The
training code uses the parent window when the crop loses either class.
[New examples](generation.md) use the same view selector.

**Decoder fitting.** The calibration split supplies up to 400,000
supervised tokens to a multinomial logistic regression over token logits
and log segment priors. A grid of 54 settings combines transition strength,
dependence on mixed-window scores and minimum run length. Viterbi decoding
is followed by a token vote within each sentence and short-run merging.
The selected setting maximizes mean token macro-F1 across passage strata.
A final shift of the human emission score controls how many calibration
originals fall below 90% H characters. The constraint uses H alone.
The final document decision uses weighted H, AA and AG mass. See
[the evaluation protocol](evaluation.md) for the separate score cutoff
used in detector comparisons.

## Evaluate the export

```sh
anagram evaluate --model ../runs/ettin/model --cache ../private/fields \
  --output ../results/ettin.json
```

Use the corresponding local model path for Qwen. Record the dataset revisions,
software versions and device. Kernels and precision can affect the scores.
Keep test data out of training and hyperparameter selection.
