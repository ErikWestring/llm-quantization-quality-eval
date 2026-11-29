# Changelog

## Unreleased

- `kl_method` option: `topk` (the default) or `full` for the exact full-vocabulary KL
  (`kl_method = "full"`).
- `top_k` default is 128.
- `exact_windows` check of the top-k KL against the exact KL on a full-vocabulary cache.
- Results schema version 5.
- `stride` below `ctx` is refused: overlapping windows are not independent, so the bootstrap
  interval would be too narrow.

## 1.0.0

- First public release.
- `qeval list` shows each config's reference, quants and corpora; `--dry-run` works for `run`,
  `run-all` and `demo`; `qeval --version`.
- Layer-swap KL for every layer of the shipped Qwen and Gemma runs, with a per-layer hero figure.
- `run`, `demo` and `report` print the headline numbers when they finish.

## 0.1.0

- Score quantized checkpoints against a BF16 reference: KL divergence, top-1 agreement and
  perplexity change, each with a 95% confidence interval.
- Measure a noise floor from the reference compared with itself, and show each result as a multiple
  of it.
- Per-layer error tables and per-quant heatmaps.
- Reports can be rebuilt from `results.json` and `per_window.parquet` without a GPU.
- Commands: `run`, `run-all`, `smoke`, `demo`, `report`, `list`.
- Vision-language checkpoints (such as Qwen3.5 FP8) load correctly, and a model that produces NaN
  weights or outputs stops the run with an error that names the problem.
