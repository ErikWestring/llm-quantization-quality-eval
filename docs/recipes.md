# Recipes

A recipe is a TOML file in `configs/`. It names one BF16 reference model, the quantized checkpoints
to score against it, the text corpora and the measurement protocol. `qeval run` turns it into a
report folder. A recipe shows how to measure a model; it does not rank the quantizations in it.

## Install

Every dependency is pinned in `pyproject.toml` and locked in `uv.lock`. Outside them, a GPU
recipe needs only Linux on x86_64, an NVIDIA GPU of compute capability 7.5 or newer and driver 580
or later: the locked torch 2.14.0+cu130 ships its own CUDA 13.0 runtime and cuDNN, so no system
CUDA toolkit is used, and no CUDA 12 build is offered. Python 3.12 is the only supported version.

```sh
uv sync --locked --extra recipes     # every backend the shipped recipes load
uv sync --locked --extra recipes --extra dev   # the same, plus the tools `make check` needs
```

Each checkpoint format needs one extra. Install only what your recipe loads:

| Extra | Package | Needed for |
| --- | --- | --- |
| `ct` | `compressed-tensors` | FP8-dynamic and GPTQ W4A16 checkpoints |
| `autoround` | `auto-round` | Intel AutoRound INT4 checkpoints |
| `bnb` | `bitsandbytes` | bitsandbytes 4-bit checkpoints (Unsloth) |
| `recipes` | all of the above | every shipped recipe |

## Shipped recipes

| Recipe | Reference | Quantized checkpoints | Extras | Hardware |
| --- | --- | --- | --- | --- |
| `demo-cpu` | Qwen3.5-0.8B | an int4 stub made in-process | none | CPU |
| `qwen3.5-4b` | Qwen3.5-4B | FP8-dynamic, GPTQ W4A16, AutoRound INT4 | `ct`, `autoround` | one GPU, 12 GiB; 32 GB RAM |
| `qwen3.5-4b-wikitext` | Qwen3.5-4B | as above, wikitext2 only | `ct`, `autoround` | one GPU, 12 GiB; 32 GB RAM |
| `gemma-4-e4b` | Gemma-4-E4B-it | Unsloth bnb 4-bit | `bnb` | one GPU, 12 GiB; 48 GB RAM |

The VRAM figures are measured; the RAM column is the recommended machine RAM, with headroom over the measured peaks of about 19 GiB (Qwen) and 35 GiB (Gemma). On an RTX 4090 the process peak was 11.5 GiB of
VRAM for both Qwen recipes and 11.3 GiB for Gemma, and peak host RSS was about 19 GiB for Qwen and
35 GiB for Gemma, most of it the reference held in host memory for the per-layer pass.
`--no-layers` lowers the host RAM need.

Each recipe carries these peaks in a `[hardware]` table (`vram_gib`, `ram_gib`). Before any
download, `qeval run` and `qeval run-all` (and their `--dry-run`) compare them with the machine: a
card with less total memory than `vram_gib`, or a Hub cache disk without room for the files still to
download, stops the run with the gap in GiB (a dry run prints the gap and goes on). Free VRAM held
by other processes, or available RAM below `ram_gib`, is only a warning.

Every repository these recipes name is public and ungated, so no Hugging Face token is needed.
Each recipe's committed output is in `results/<recipe>/`.

## Run one

```sh
uv run qeval run configs/qwen3.5-4b.toml --dry-run                      # validate, check repos, print the plan
uv run qeval run configs/qwen3.5-4b.toml --out results --cache cache    # the real run
```

`--dry-run` loads the config, checks that every pinned repository is reachable and checks the GPU:
driver R580 or newer, a torch built for CUDA 13 that can reach the card, and compute capability
7.5 or newer. A GPU that fails any of these stops the dry run, and a real run, with the fix; a
machine with no GPU passes and runs on the CPU. Below capability 8.0 bf16 is emulated, so a run is
slower and need not match `results/` bit for bit. Run it first. A real run writes `results/<name>/` with `report.md`, `results.json`,
`per_window.parquet`, the per-layer tables and heatmaps, `env.json` and `run.jsonl`. A failed run
writes `FAILED.md` with the cause instead of a partial report.

The plan `--dry-run` prints for `qwen3.5-4b.toml` (the per-request HTTP log lines are left out):

```text
gpu: NVIDIA GeForce RTX 4090, compute capability 8.9, driver 595.91.07, CUDA 13.0, bf16 native
run: qwen3.5-4b
reference: Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
protocol: 65536 tokens per corpus = 32 windows of 2048, top-128, bf16, seed 0
exact KL: full-vocabulary check on the first 16 windows
quants (3):
  fp8-dynamic: RedHatAI/Qwen3.5-4B-FP8-dynamic@397b7ba47a99b3221ebfc0cfc5a279118cb733ad
  gptq-w4a16: RedHatAI/Qwen3.5-4B-quantized.w4a16@7a613872f394578b0b52b683ff4ac47516b4bcaf
  autoround-int4: Intel/Qwen3.5-4B-int4-AutoRound@0a857215cab37e8caa857a053005a73cf98ff2c4
corpora (3):
  wikitext2: wikitext-2-raw-v1 / test
  c4: en / validation
  python: - / train
dry run: nothing was loaded or written
```

The per-layer pass is on by default; `--no-layers` skips it, and `--layers` turns it back on. It
adds extra forward passes to every run (the layer swap visits each decoder layer); its cost has
not been measured separately.

To try the tool with no GPU and no download of a large model, run `uv run qeval demo`.

## Write your own

Copy a shipped config and change it:

```toml
name = "my-model"

[reference]
repo_id = "org/model-bf16"
revision = "<full 40-character commit hash>"

[protocol]
ctx = 2048          # window length in tokens
stride = 2048       # must equal ctx: overlapping windows are refused
tokens = 65536      # tokens scored per corpus
top_k = 128          # the KL is computed on the reference's top-k tokens plus a tail bucket
dtype = "bf16"      # one dtype for every model in the recipe
seed = 0
exact_windows = 16  # windows also scored with the full vocabulary, to measure the top-k gap

[[quants]]
name = "my-quant"
[quants.model]
repo_id = "org/model-int4"
revision = "<full 40-character commit hash>"

[[corpora]]
name = "wikitext2"
repo_id = "Salesforce/wikitext"
revision = "b08601e04326c79dfdd32d625aee71d232d685c3"
config = "wikitext-2-raw-v1"
split = "test"
```

Every revision must be a full 40-character commit hash, never a branch or tag; the loader rejects
anything else. One `dtype` applies to every model, so a checkpoint that cannot run in it (for
example an fp16 build under `bf16`, which scores NaN) is not a fit. Use a quantized checkpoint
derived from the reference, so both share a tokenizer.

If a quant was calibrated on one of the scored corpora, set `calibration_set = "<corpus name>"` in
its `[[quants]]` table. The report then lists that corpus in the quant's "calibrated on eval data" column, since its score is optimistic. The default
is unknown, which raises no flag, and no shipped config sets it.

Adding a second quant, or keeping more of the distribution, is a small diff:

```diff
 [protocol]
-top_k = 128
+top_k = 128

+[[quants]]
+name = "my-other-quant"
+[quants.model]
+repo_id = "org/model-int8"
+revision = "<full 40-character commit hash>"
```

## Score your own prompts

Add a `[[corpora]]` block to a run config. A Hub prompt set uses `name = "prompts"`; a file on your
machine uses `name = "private-prompts"`, with its path as `repo_id` and the output of
`sha1sum <file>` as `revision`:

```toml
[[corpora]]
name = "prompts"
repo_id = "org/my-prompts"
revision = "<full 40-character dataset commit hash>"
split = "train"
column = "prompt"                # optional: detected when left out

[[corpora]]
name = "private-prompts"
repo_id = "/data/my-prompts.jsonl"
revision = "<sha1 of the file>"
split = "train"
```

Check it with `uv run qeval run <config> --dry-run`, then run it as usual. Prompt text from a private
file never reaches a log or a result. Row shapes, file types and the sha1 pin:
[README, "Your own prompts"](../README.md#your-own-prompts).

## Reading the numbers

The headline KL uses the reference's top-k tokens plus a tail bucket, so it is a lower bound on the
exact KL. `exact_windows` measures how far apart the two are on a few windows. How to read a row,
the noise floor and the confidence intervals: [method_evaluation.md](method_evaluation.md).
