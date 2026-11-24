---
title: Architecture map (ARCHITECT.md)
status: living
owner: maintainers
last_reviewed: 2026-11-24
generated_from: import-graph + AST (scripts/gen_module_view.py -> docs/arch_module_view.txt)
---

# qeval architecture map

The short map. The long form, with diagrams and the requirement-to-file table, is
[docs/architecture.md](docs/architecture.md). The full module list, generated from the code, is
[docs/arch_module_view.txt](docs/arch_module_view.txt).

## 1. System context

`qeval` is a command-line tool. It reads a run config (TOML), loads a BF16 reference model and N
quantized builds from Hugging Face, and a text corpus. It writes a result folder (`results.json`,
`report.md`, plots, per-window parquet). External actors: the Hugging Face hub and `transformers`,
`datasets`, `torch`, and the local file system. There is no server and no database.

## 2. Modules

`core <- adapters <- app <- cli`, one line each. The per-module list is generated.

- `core`: schema, results, ports, KL and bootstrap maths, errors. No file I/O, no environment reads.
- `adapters`: Hugging Face models and corpora, teacher cache, report writer, parquet store,
  loaders, layer analysis. Implements the core ports.
- `app`: use cases (`run_eval`, `run_all`, `smoke`, `demo`, `layer_views`, `layer_swap`,
  `regenerate`) and `wiring.py`, the composition root.
- `cli`: the `qeval` Typer commands; a thin shell.

## 3. Components

Only the non-trivial ones: `core/scoring` (top-k KL, bootstrap intervals), `adapters/analysis`
(per-block local and propagated error, layer swaps), `adapters/report.py` with
`adapters/report_plots.py` (every figure), `app/layer_views.py` (the per-layer views of a run).

## 4. Key flows

- Run: `config.toml` -> `load_config` -> `run_eval` -> corpus windows -> reference teacher cache ->
  per-quant top-k KL -> bootstrap intervals and noise floor -> `Results` -> `FileReport`.
- Layer views (`--layers`): `layer_views` -> `adapters.analysis` error per module and Linear ->
  `app/layer_swap.py` KL -> `layers.md`, `layers.csv`, `layers.png`, `heatmap.png`.
- No-GPU path: `qeval report RUN_DIR` -> `app/regenerate.py` -> `results.json` + parquet -> `report.md`.

## 5. Import rules

Machine-enforced by `import-linter` (`make layers`, part of `make check`):

- `cli > app > adapters > core`, exhaustive: a layer imports only layers to its right.
- Adapters are independent: no adapter package imports a sibling. `adapters.analysis` and
  `adapters.platform` are bases that import no sibling adapter.
- `cli` reaches adapters only through `app/wiring.py`.
- `core` does no file I/O and reads no environment (semgrep `.semgrep/arch_rules.yml`).

## 6. Where X goes

- A port (an interface the pipeline needs): `core/ports.py`.
- A domain shape or the run config: `core/schema.py`; what a run writes: `core/results.py`.
- Statistics and divergence maths: `core/scoring/` and `core/stats.py`.
- File, network or Hugging Face access: `adapters/`.
- A use case that orchestrates ports: `app/`; building adapters for the CLI: `app/wiring.py`.
- A command-line flag or command: `cli/main.py`.
- A figure: `adapters/report_plots.py`; the report text: `adapters/report.py`.

## 7. Kept true

`scripts/gen_module_view.py` builds the module view from the import graph (grimp) and the module
docstrings (AST). `tests/contract/test_module_view_drift.py` fails when the committed
`docs/arch_module_view.txt` differs from the code, and `tests/contract/test_architect_map_drift.py`
fails when this file loses a section, names a path that does not exist or omits a layer.
A structural change (a new module or a changed import direction) updates this file and the module
view in the same commit.
