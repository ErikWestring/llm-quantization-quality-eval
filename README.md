# llm-quantization-quality-eval (`qeval`)

<p align="center"><img src="docs/assets/banner.svg" alt="qeval: KL to the BF16 reference, against a measured noise floor" width="100%"></p>

![license MIT](https://img.shields.io/badge/license-MIT-blue) ![python 3.12](https://img.shields.io/badge/python-3.12-blue) ![line coverage 99%+](https://img.shields.io/badge/line%20coverage-99%25%2B%20enforced-brightgreen) [![ci](https://github.com/ErikWestring/llm-quantization-quality-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/ErikWestring/llm-quantization-quality-eval/actions/workflows/ci.yml)

**Measures the quality loss of quantized LLMs, with confidence intervals and a noise floor.**

## When to use this repo

| You want to | You give it | You get back (example, Qwen3.5-4B) |
| --- | --- | --- |
| **Compare quants from Hugging Face** | the BF16 model and 2 or more quantized builds of it (FP8, GPTQ, AutoRound, bnb 4-bit) | FP8 moves the output 8.3x as far as noise does and keeps the top token 98.1% of the time; GPTQ 53.9x and 91.8% |
| **Check your own quant** before you ship it | your checkpoint next to its BF16 original | one KL value with a 95% interval, in the same table as any other quant |
| **Tell a real gap from noise** | nothing extra | a noise floor of 0.0011, measured as BF16 against itself, and each quant as a multiple of it |
| **Find where the damage is** | nothing extra | KL per decoder layer, with full-attention layers separate from the others |
| **Let others repeat the run** | a config with pinned revisions | `results.json`, an environment record and a report that rebuilds without a GPU |

KL measures how far a quant drifted from the reference, not whether its answers are right.

<p align="center"><img src="docs/assets/hero.png" alt="Mean KL and top-1 agreement per quant against the noise floor, and the KL cost of each decoder layer, Qwen3.5-4B" width="100%"></p>

*How to read it:* top left, mean KL per corpus (log scale, lower is better); a point above the
dashed noise floor is a real change, not noise. Top right, top-1 agreement.
Bottom, each point quantizes one decoder layer alone, so the tall points are the layers worth
keeping in higher precision.

[Quickstart](#quickstart) · [Use it on your models](#using-it-on-your-own-models) · [Results](#results) · [How it works](#how-it-works) · [Sample report](results/qwen3.5-4b/report.md) · [Per-layer view](results/qwen3.5-4b/layers.md)

`qeval` measures how far a quantized model's output moves from that of the original, and which layers
account for it. The results below use four terms:

- **KL** (Kullback-Leibler divergence): how far the quant's next-token probabilities moved from the
  BF16 model's, averaged over every scored token. 0 means identical.
- **Top-1 agreement**: how often both models pick the same most likely next token.
- **Noise floor**: the KL of the BF16 model against itself at another batch size. A quant within it
  cannot be told apart from the reference; "8.3x" means 8.3 times that floor.
- **95% CI**: the range the mean falls in when the text is resampled (a BCa bootstrap over windows).
  Each corpus has 32 windows of 2,048 tokens, so the interval rests on 32 resampled units.

**Qwen3.5-4B on wikitext2**, from `results/qwen3.5-4b/report.md` (noise floor 0.0011, bits/weight
column left out). GPTQ moves the model 53.9x more than noise does:

| quant | GiB | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] | top-k gap |
| --- | --- | --- | --- | --- | --- | --- |
| fp8-dynamic | 6.86 | 0.0088 [0.0077, 0.0113] | 8.3x | above noise | 0.981 [0.979, 0.982] | 5.2% |
| gptq-w4a16 | 4.52 | 0.0573 [0.0537, 0.0631] | 53.9x | above noise | 0.918 [0.916, 0.921] | 6.5% |
| autoround-int4 | 3.65 | 0.0461 [0.0422, 0.0522] | 43.3x | above noise | 0.932 [0.929, 0.934] | 5.9% |

"top-k gap" is how much lower the headline top-128 KL is than the full-vocabulary KL, as a share of
the full value, on the first 16 of the 32 windows. Across all 12 quant and corpus rows of the three
recipes it is 0.9% to 9.2%, and the order of the quants by KL is the same either way.

## Quickstart

What you need outside the venv:

- Linux on x86_64 and [uv](https://docs.astral.sh/uv/). uv fetches Python 3.12 itself if you
  don't have it.
- For the GPU recipes: an NVIDIA GPU of compute capability 7.5 or newer (Turing onwards) and
  driver 580 or later. The locked torch (2.14.0+cu130) brings its own CUDA 13.0 and cuDNN, so no
  system CUDA toolkit is needed. There is no CUDA 12 build.
- No Hugging Face token: every shipped recipe uses public, ungated repositories.

It is tested on Ubuntu 22.04 (glibc 2.35) with driver 595 and an RTX 4090. The demo below runs
on the CPU.

```sh
git clone https://github.com/ErikWestring/llm-quantization-quality-eval.git && cd llm-quantization-quality-eval
uv sync --locked
uv run qeval demo          # no GPU needed (uses one if present), a few minutes on CPU, writes results/demo/; first run downloads ~1.6 GB
```

![Terminal recording: qeval rebuilds the demo report and prints its table](docs/assets/demo.gif)

The recording is made by [docs/demo.sh](docs/demo.sh). The demo quantizes Qwen3.5-0.8B to int4
on the fly with a crude round-to-nearest scheme and scores it. That is a deliberate stress example,
not a typical int4 result: real checkpoints (GPTQ, AutoRound) lose far less, as the table above
shows. `results/demo/report.md`, made on an RTX 4090, prints this row for `rtn-int4`. A CPU run
gives a slightly different mean KL, because CPU and GPU kernels round in a
different order:

| Measure | Result | 95% interval | What it tells you |
| :--- | ---: | :---: | :--- |
| Mean KL to BF16 | **0.2041** | 0.1946 to 0.2148 | How far the output distribution moved; 0 means identical, up to float32 rounding (about 1e-7) |
| Same top-1 token | **71.7%** | 69.9% to 73.3% | How often both models pick the same next token |
| Change in token perplexity | +13.2 | +11.7 to +14.8 | Secondary: how much worse the quant predicts the text |

The demo reports no size: the int4 rounding happens in memory and no checkpoint is written, so
there is no file to measure. Bits/weight is the effective width, 8 x text-weight bytes / the reference's text-weight
count (read from the safetensors headers). It includes scales and the tensors a checkpoint keeps
in 16-bit, such as embeddings, so it sits above the nominal width and differs between tools.

Your numbers will differ slightly with the CPU and library versions. The demo's noise floor is
zero on CPU, so its "x floor" column is not meaningful; GPU runs measure a real floor.

The demo also writes per-layer error tables and heatmaps (`layers.md`, `heatmap.png`).

## What you get

The headline table above shows the first three items; the rest come from the same
`results/qwen3.5-4b/report.md`:

- **Drift**: KL divergence (mean, median, p99, p99.9, max) and top-1 agreement.
- **Noise floor**: the BF16 model compared with itself under different batch sizes (0.0011 on
  wikitext2 here), so every mean is also shown as a multiple of it and labelled "above noise" or
  "within noise".
- **Confidence intervals**: a 95% bootstrap interval on every mean.
- **Per-layer damage**: for FP8, the attention blocks of layers 15 and 11 have the largest local
  error (about 7 percent relative L2); `layers.md` lists the top modules and `heatmap.png`
  shows all layers.
- **KL method**: the default `kl_method = "topk"` keeps the reference's top 128 tokens plus one bucket for the rest, a lower bound on the full KL that keeps the quant order. `kl_method = "full"` is the exact full-vocabulary KL (about 64 GB of scratch disk per corpus). Every number in this README was measured with top 128.
- **Exact-versus-top-k check**: the top-k cache keeps only the top 128 probabilities per position, so
  KL is a lower bound. On the first 16 windows of wikitext2 the full-vocabulary KL for GPTQ is
  0.059454 against 0.055606 from the top 128 (a 6.5% gap), and the report prints both.
- **Perplexity change**, as a secondary number.

![Per-layer error, Qwen3.5-4B](results/qwen3.5-4b/layers.png)

*How to read it:* one line per quant; the y axis is each layer's output error relative to its
size (local relative L2, averaged over the layer's weight types). A peak marks a layer the quant
handles badly, and a line that stays high throughout marks a quant that loses everywhere.

Each quant is reported against the reference on its own. Different quants are tuned for different
goals, and a lower KL does not make one better for your use.

## What a run writes

One folder per config, for example [`results/qwen3.5-4b/`](results/qwen3.5-4b/):

| file | holds |
| --- | --- |
| `report.md` | the headline table per corpus, noise floors, protocol and caveats |
| `layers.md` | per decoder layer: NMSE in dB (local and propagated) and the KL of swapping in that one layer, then the worst modules and Linears |
| `layers.csv` | the same numbers for every layer, module and Linear, one tidy table |
| `results.json` | every number with its interval, schema-versioned; `qeval report` rebuilds the rest from it |
| `per_window.parquet` | the KL of every scored window, so a report needs no GPU |
| `run.jsonl` | the run's event log (`run` and `run-all` only, not `demo`) |
| `FAILED.md` | written instead of a report when a run dies: what failed and the traceback |
| `env.json` | library versions and hardware |
| `kl_<corpus>.png` | KL per quant against the noise floor |
| `layers.png`, `heatmap.png` | per-layer local error, and one error map of all quants with GDN and full-attention layers apart; the per-layer swap KL is in `layers.md` |

`run-all` also writes `results/INDEX.md` (generated, not committed) next to the run folders: one line per run that holds a report.

## Using it on your own models

A run is one TOML file: the reference model, the quantized checkpoints, the text corpora and the
settings, each pinned by full revision hash.

To score your own quants, copy a config and replace the four marked values:

```sh
cp configs/qwen3.5-4b.toml configs/my-model.toml
```

```toml
name = "my-model"                          # 1. any name; the report goes to results/<name>/

[reference]
repo_id = "Qwen/Qwen3.5-4B"                # 2. the BF16 model on Hugging Face
revision = "<40-character commit hash>"    # 3. its commit, see the command below

[[quants]]
name = "my-quant"                          # a label for the report table
[quants.model]
repo_id = "Intel/Qwen3.5-4B-int4-AutoRound"  # 4. a quantized build of the SAME model
revision = "<40-character commit hash>"
```

Keep the `[protocol]` and `[[corpora]]` tables as they are. Get the hash for each repo with
`curl -s https://huggingface.co/api/models/<repo_id> | jq -r .sha` (a branch or tag name is rejected,
so a result can always be reproduced). Add one `[[quants]]` block per checkpoint to compare several.

### Your own prompts

Besides the three built-in corpora, a run can score KL on a prompt set of your choice. Add one
`[[corpora]]` block per source (at most one of each kind):

```toml
[[corpora]]                     # a Hub dataset of prompts or chats
name = "prompts"
repo_id = "HuggingFaceH4/ultrachat_200k"
revision = "<40-character dataset commit hash>"
split = "test_sft"
column = "messages"             # optional: detected when left out

[[corpora]]                     # a private file on this machine
name = "private-prompts"
repo_id = "/data/my-prompts.jsonl"
revision = "<sha1 of the file>"  # sha1sum /data/my-prompts.jsonl
split = "train"
```

A row can be plain text (`text`, `prompt`, `instruction`, `question` or `content`), an OpenAI-style
chat (`messages`, turns with `role` and `content`) or a ShareGPT chat (`conversations`, turns with
`from` and `value`). Chats are rendered with the reference model's own chat template, so the KL is
measured on the text the model really sees. As with the built-in corpora, the rows are joined into
one stream and cut into fixed windows, so a window can start mid-row and a chat's own start tokens
can fall inside a window; every arm sees the same windows. A private file may be `.jsonl`, `.json`, `.txt`, `.csv`
or `.parquet`.

A private file is pinned like a Hub commit: `revision` is its sha1, and a run stops with the real
sha1 if the file has changed. Prompt text is never written to a log, an error message or the
results; the cache and the results name the file by its bare file name only. Results from a private
file cannot be reproduced by anyone without the file, so do not publish them as a benchmark.

```sh
uv run qeval run configs/my-model.toml --dry-run   # checks the config and that every repo is reachable; loads nothing
uv run qeval run configs/my-model.toml --out results --cache cache
uv run qeval report results/my-model               # rebuild the report from results.json, no GPU needed
```

Other commands: `qeval list configs` shows the shipped configs, `qeval smoke <config>` checks one
can run, and `qeval run-all configs/suite.toml` runs the GPU configs listed in the suite and writes
an index page.

`configs/` holds ready-to-run recipes (see the table below). Every dependency is pinned in
`pyproject.toml` and locked in `uv.lock`. Each checkpoint format needs one extra:
`uv sync --locked --extra ct` (compressed-tensors), `--extra autoround` or `--extra bnb`; or
`--extra recipes` for all of them. [docs/recipes.md](docs/recipes.md) explains how to run a recipe
and how to write your own.

`qeval --version` prints the version. Exit codes: 0 success, 1 an error, 2 a usage error
(unknown command, missing file argument). A recognised error (a bad config, a failed run, a corrupt
results file, a full disk) is printed as one line on stderr. An unexpected one, such as running out
of GPU memory, shows its traceback.

The BF16 model's output on each text is stored in `cache/` the first time and reused. Scoring
another quant later does not load the BF16 model again.

## Results

The shipped configs are runnable examples. Each one was run once end to end;
its output is in `results/<config>/`, or `results/demo/` for `demo-cpu` (`report.md`, `results.json`, per-layer views, `env.json`).
Every quant gets its own row against the BF16 reference, with a confidence interval and a
"within noise" or "above noise" label. The report never compares quants with one another.

| config | what it shows | extras | hardware | layer views |
| --- | --- | --- | --- | --- |
| `demo-cpu` | the whole pipeline on a tiny model | none | CPU | NMSE, swap KL |
| `qwen3.5-4b` | FP8, GPTQ and AutoRound checkpoints on three corpora | `ct`, `autoround` | 12 GiB GPU, 32 GB RAM | NMSE, swap KL |
| `qwen3.5-4b-wikitext` | the same checkpoints on one corpus | `ct`, `autoround` | 12 GiB GPU, 32 GB RAM | NMSE, swap KL |
| `gemma-4-e4b` | an unsloth bnb 4-bit checkpoint | `bnb` | 12 GiB GPU, 48 GB RAM | NMSE, swap KL |

The RAM figure is the recommended machine RAM, with headroom over the measured peak host RSS of about 19 GiB (Qwen) and 35 GiB (Gemma); see [docs/recipes.md](docs/recipes.md).

<p align="center"><img src="docs/assets/tradeoff.png" alt="Checkpoint size against mean KL to the BF16 reference on wikitext2, with 95% CIs, the noise floor and the BF16 size, for Qwen3.5-4B and Gemma-4-E4B-it" width="100%"></p>

What each checkpoint saves on disk next to how far its output moved. Every point is scored against
its own BF16 reference; the dashed line is the noise floor (BF16 measured against itself), and
the dotted line is the BF16 size. `python scripts/make_tradeoff.py docs/assets/tradeoff.png
results/qwen3.5-4b results/gemma-4-e4b` redraws it from the committed `results.json` files.

For Qwen3.5-4B, `layers.md` also has the layer-swap KL: the full-vocabulary KL when only that one
decoder layer comes from the quantized build and every other layer from the reference.

Gemma's `layers.md` has the same per-module error and layer-swap KL for all 42 layers. The
bnb 4-bit layers keep their weights packed, so each one is read back as the dense weight it
applies before it is swapped in.

Two Gemma numbers look odd and are not errors in the table. Its noise floor (0.010 on
wikitext2, 0.011 on c4 and 0.005 on python, from 32 windows with wide intervals) is several times
the Qwen floor (0.001), so only a KL well above 0.010 counts as a real difference for this model. Its delta token perplexity is negative (-50 on wikitext2) although
the KL is 0.43 and top-1 agreement is 0.77. Gemma-4-E4B-it is an instruction-tuned model scored on
raw text, and a perplexity gain with a large KL means the quant spreads probability differently,
not that it is better. The KL is the number to read; the perplexity change is a secondary figure.
The cause of the higher floor has not been isolated.

The headline KL is a lower bound: it covers the reference's top 128 probabilities plus a tail
bucket.
Configs with `exact_windows` also run a full-vocabulary check on the first windows, and the report's
"Exact KL check" section prints both numbers and the gap.

## How it works

```mermaid
flowchart LR
    cfg["run.toml<br/>pinned revisions"] --> ref["BF16 reference<br/>top-128 cache per window"]
    ref --> floor["noise floor<br/>BF16 vs BF16, two batch sizes"]
    ref --> score["score each quant<br/>KL, top-1, token PPL"]
    cfg --> score
    score --> ci["bootstrap CIs<br/>resample windows"]
    floor --> ci
    ci --> rep["report.md + plots"]
    score --> lay["per-layer error<br/>local, propagated, layer-swap KL"]
    lay --> rep
```

For each text window the BF16 model's top 128 next-token probabilities and the leftover probability mass are stored. Each quant is run on the same windows and compared with them. Confidence intervals
resample whole windows. See [docs/method_evaluation.md](docs/method_evaluation.md) for the
protocol and [docs/architecture.md](docs/architecture.md) for the code layout. The
[documentation index](docs/README.md) lists the requirement, design and test documents behind both.

## Testing

Tests run on CPU with fake model and corpus ports, so the suite needs no GPU and no download:

- `tests/unit`: scoring math, statistics, stores, report rendering, the CLI.
- `tests/integration` and `tests/e2e`: the pipeline end to end on a tiny Llama.
- `tests/contract`, `tests/parity`, `tests/property`: port contracts, the numpy and torch KL
  implementations agreeing, and Hypothesis properties of the estimators.

`make check` runs the unit tests with a 99 percent line coverage floor, the one the coverage badge
claims, and CI runs it; `make test-full` adds the integration and e2e tests under the same floor. Per-suite test counts are in [docs/quality.md](docs/quality.md).

## Limitations

- The built-in corpora are scored as raw text, the usual setup for KL comparisons. Chat-formatted
  scoring needs a prompt set of your own (see "Your own prompts").
- There is no held-out corpus. A quant whose config sets `calibration_set` to a scored corpus is
  flagged in the table; the default is unknown, and no shipped config sets it.
- KL measures drift from the reference, not task accuracy.
- Each result is one run. The confidence intervals cover resampling of the text windows only, not
  run-to-run variation from batch size, kernels or seed.

## Development

```sh
make sync     # uv sync --locked --extra dev: the gate's tools (add --extra recipes to keep the backends)
make check    # ruff, basedpyright, import-linter, semgrep, pytest, publish-gate
make quality  # regenerate docs/quality.md
```

[docs/quality.md](docs/quality.md) is the generated record of the gate results (lint, types, import
contracts, complexity, coverage and the test count per suite); the publication gate fails when it
is stale.

`scripts/publish_check.py` and its rules in `scripts/publish_check_rules/` are that publication
gate. They are release hygiene, not part of the evaluator: they scan the tree and the full git
history for leaked secrets and private paths, broken links and anchors, stale generated docs,
unpinned CI actions and commit-message format. `make check` runs the groups that do not need
history; CI runs all of them (`make publish-check`).

## License

MIT, see `LICENSE`. The models and corpora a run downloads keep their own licences: see [docs/licences.md](docs/licences.md).
