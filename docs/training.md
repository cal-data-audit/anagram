# Train a detector

[Install Ettin](../README.md#try-it-on-cpu) and [download both datasets](data.md#getting-the-data)
for the same month. Run the commands from `anagram/`. The trainer downloads
the base model on first use.

## Test the pipeline on CPU

Use `--mode smoke` to train on a small sample, select a checkpoint and
calibrate the detector. Then score the example file with your model.

```sh
anagram train --mode smoke --config configs/ettin-400m.yaml --output ../runs/check
anagram detect examples/input.txt --model ../runs/check/model
```

Expect `Detector ready` followed by a JSON prediction.

For Qwen, switch to the
[Qwen environment](../README.md#install-options), use `configs/qwen-0.8b.yaml`
and change both paths from `../runs/check` to `../runs/qwen-check`.

| Mode at `2026-11` | Training | Dev selection | Dev calibration |
| --- | ---: | ---: | ---: |
| `smoke` | 32 | 16 | 32 |
| `full` (default) | 61,390 | 1,435 | 8,627 |

## Train and evaluate

Choose one model below. Full training exports a `model/` folder.
The second command evaluates that model on AnagramBench.

**Ettin 0.4B**

```sh
anagram train --config configs/ettin-400m.yaml --output ../runs/ettin
anagram evaluate --model ../runs/ettin/model --output ../results/ettin.json
```

**Qwen 0.8B**

```sh
anagram train --config configs/qwen-0.8b.yaml --output ../runs/qwen
anagram evaluate --model ../runs/qwen/model --output ../results/qwen.json
```

See [how to read the report](evaluation.md#interpret-the-metrics).
Use the test split only for final evaluation.

## Manage a training run

* Add `--prepare-only --workers 4` to build the token cache on CPU and
  inspect `tokens.json` before training. Reuse the directory to train.
* CPU runs use float32. On a CUDA device with bfloat16 support, pass
  `--device cuda:0`. For Qwen on CUDA, install the `qwen` extra.
* To resume, repeat the training command. Use a new directory if the inputs
  or recipe change. Ettin saves at epoch boundaries. Qwen also saves every
  100 updates.
* Use `--extra` to include [additional training examples](generation.md#extend-training).

Save `run.json` and `calibration.json` with your results. They record the
inputs, software, device and fitted settings. Token caches can contain
source text.

## How the recipes work

Both models read [prepared passages](inference.md#which-text-was-assessed)
in overlapping windows of 512 tokens, advancing 256 tokens at a time.
The last window ends at the final token. Training has three objectives.
Each loss is normalized over its valid targets in the optimizer batch.

* **Token label** predicts [H, AA or AG](inference.md#document-decisions). Special, blank, ambiguous and
  class-crossing tokens receive no token loss.
* **AI share** predicts one of 15 buckets, rounding 14 times the weighted
  fraction of AI characters in a window. Each token covers characters
  up to the next token start.
* **Mixing** predicts whether more than 15% of supervised tokens fall
  outside the largest class.

Both recipes use AdamW and clip the gradient norm at 1. The trainer picks
the checkpoint with the highest token macro-F1 on the selection rows in dev.

[**Ettin-400M**](../configs/ettin-400m.yaml) fine-tunes the encoder on
shuffled windows. The heads train at five times the encoder rate. The
cosine schedule includes 8% warmup and a 10% floor. The best checkpoint
starts the crop stage and remains eligible for selection.

[**Qwen-0.8B**](../configs/qwen-0.8b.yaml) fits LoRA adapters in stages.
It trains the segment head first, then all three heads with one rotating
window per passage. Each input repeats the tokens twice before padding,
so every token in the second copy has seen the whole passage. Token logits
come from the second copy. The last hidden state supplies the other two
heads. Each selected adapter merges into the backbone before the next stage.

**Boundary crops** help the detector learn where the label changes.
The trainer selects up to three excerpts around a change, keeping sentences
intact. Dataset order breaks duplicate ties. The `crop_seed` field controls
which excerpt or original window the trainer uses. It falls back to the
original window if tokenization loses either label.

**Calibration** fits a multinomial logistic regression to token logits
and log segment priors on up to 400,000 supervised dev tokens. The decoder
selects among 54 settings by mean token macro-F1 across passage strata.
It adjusts the human prior using the fraction of calibration originals
with less than 90% H. The [document verdict](inference.md#document-decisions)
uses weighted character counts. The [evaluation thresholds](evaluation.md#interpret-the-metrics)
apply separately.
