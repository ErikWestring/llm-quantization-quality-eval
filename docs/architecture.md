# Architecture

`qeval` scores quantized LLMs against their BF16 reference: per-token KL divergence with bootstrap confidence intervals, measured against a noise floor. The code is layered so the maths can be tested without a model, a GPU or a network.

## Start reading here

1. `core/schema.py`: the run configuration (`RunConfig`, `EvalProtocol`, `QuantSpec`).
2. `core/ports.py`: the two ports the pipeline needs (`ModelPort`, `CorpusPort`).
3. `app/run_eval.py`: the use case, one reference against N quants; `app/eval_stages.py` holds its two stages (reference, then each quant). Full-vocabulary KL (the default) runs one pass per corpus so its float32 reference traces are dropped before the next corpus; top-k KL runs one pass over all corpora.
4. `core/results.py`: what a run writes (`Results`).
5. `app/wiring.py`: builds the model and corpus adapters for the CLI. The use cases also construct the teacher cache, report writer and layer analysis themselves (these have no port).

## Diagram

Imports point inward. Every layer may import `core`; `cli` reaches adapters only through `app/wiring.py`, the composition root.

```mermaid
flowchart LR
    cli["cli (Typer commands)"] --> app["app (use cases, wiring.py)"]
    app --> adapters["adapters (HF models, corpora, cache, report)"]
    adapters --> core["core (schema, ports, maths)"]
    app --> core
    cli --> core
    wiring["app/wiring.py"] -. builds .-> adapters
    core -. defines .-> ports["ModelPort, CorpusPort"]
    adapters -. implement .-> ports
```

Data flow of one run:

```mermaid
flowchart TD
    cfg["config.toml"] --> load["load_config"] --> run["run_eval"]
    run --> corp["CorpusPort.windows: token windows"]
    run --> ref["ModelPort.forward_logprobs (reference): teacher top-k cache"]
    run --> q["per quant: forward_logprobs: top-k KL per token (full-vocabulary KL with kl_method = full)"]
    q --> stats["bootstrap CIs and noise floor"]
    stats --> res["Results"]
    res --> rep["FileReport: results.json, report.md, plots"]
    res --> pq["per_window.parquet"]
```

Per-layer views (`--layers`) and the no-GPU path:

```mermaid
flowchart LR
    lv["app/layer_views"] --> an["adapters.analysis: module and Linear error"]
    lv --> sw["app/layer_swap: KL with one build layer in the reference"]
    an --> out["layers.md, layers.csv, layers.png, heatmaps"]
    sw --> out
    rd["qeval report RUN_DIR"] --> rg["app/regenerate"] --> js["results.json + per_window.parquet"] --> md["report.md"]
```

## From requirement to file

| Requirement | Design | Components and modules | Tests | Output a user sees |
|---|---|---|---|---|
| [PRD-001](prd/PRD-001-qeval.md) run an evaluation | [DS-001](design/DS-001-qeval.md) | C-1 config gate (`core/schema.py`, `adapters/config_loader.py`), C-2 model runner (`adapters/hf_model.py`), C-3 teacher cache, C-7 smoke and demo | `tests/unit`, `tests/integration`, `tests/e2e` | `results/<run>/results.json` |
| [PRD-002](prd/PRD-002-measurement.md) measurement | [DS-002](design/DS-002-measurement.md) | C-4 divergence scorer (`core/scoring/`, `core/stats.py`, `app/score_quant.py`) | `tests/unit`, `tests/parity` | KL and CI rows in `report.md` |
| [PRD-003](prd/PRD-003-layer-analysis.md) layer analysis | [DS-003](design/DS-003-layer-analysis.md) | `app/layer_views.py`, `app/layer_swap.py`, `adapters/analysis/` | `tests/unit/test_layer_swap.py` | `layers.md`, `layers.csv`, `layers.png`, heatmaps |
| [PRD-004](prd/PRD-004-reporting.md) reporting | [DS-004](design/DS-004-reporting.md) | C-6 result store (`adapters/report.py`, `adapters/results_store.py`, `app/regenerate.py`) | `tests/integration/test_report.py` | `report.md`, plots, `per_window.parquet` |
| [PRD-005](prd/PRD-005-cli-operations.md) CLI operations | [DS-005](design/DS-005-cli-operations.md) | `cli/main.py`, `app/run_all.py`, `app/wiring.py` | `tests/e2e` | `qeval` commands, `results/INDEX.md`, `FAILED.md` |

The per-requirement chain (AC to test to oracle) is in [rtm.md](rtm.md).

## Layers

| Layer | Holds | Rule |
|---|---|---|
| `core` | schema, results, ports, KL and bootstrap maths, errors | free of file I/O and environment access (semgrep enforces both); it uses torch and numpy for the maths and imports nothing outward |
| `adapters` | Hugging Face models and corpora, teacher cache, RTN int4, layer analysis, report writer, per-window parquet store, config and results loaders | implements core ports; independent of sibling adapters |
| `app` | use cases (`run_eval`, `run_all`, `smoke`, `demo`, `layer_views`, `layer_swap`, `regenerate`), `context.py` (the ports a run uses) and `wiring.py` | orchestrates the ports and, where a use case needs one, imports a concrete adapter directly; `wiring.py` is the composition root for the CLI |
| `cli` | the `qeval` Typer commands | thin shell: parses arguments, calls `app.wiring`, maps errors to exit codes |

Shared bases: `adapters.platform` (atomic file writes; folder, GPU and resource preflight checks) and `adapters.analysis` (block hooks for the per-block error; the layer swap itself is `app/layer_swap.py`) may be imported by sibling adapters but import none themselves.

## Where new code goes

- A port (an interface the pipeline needs): `core/ports.py`.
- A domain shape or the run config: `core/schema.py`; what a run writes: `core/results.py`.
- Statistics and divergence maths: `core/scoring/` and `core/stats.py`.
- File, network or Hugging Face access: `adapters/`.
- A use case that orchestrates ports: `app/`; building adapters for the CLI: `app/wiring.py`.
- A command-line flag or command: `cli/main.py`.
- A figure: `adapters/report_plots.py`; the report text: `adapters/report.py`.

## Enforced contracts (import-linter)

Defined in `pyproject.toml`, run by `make check`:

- **layers**: `cli > app > adapters > core`, exhaustive.
- **Tested, not import-linted: two KL implementations, one definition**: `_Batch.kls` (numpy, over `TokenPosition` lists, used by `meter`) and `topk_kl` (torch, over cached tensors, used by the run) compute the same top-k plus tail KL; `tests/parity` pins them together.
- **adapters are independent**: no adapter package imports a sibling.
- **adapters.analysis is a base** and **adapters.platform is a base**: neither imports a sibling adapter.
- **cli reaches adapters only through app.wiring**.

Also enforced: a module-cycle test (`tests/contract/test_import_acyclic.py`) and two semgrep rule files in `.semgrep/`:

- `arch_rules.yml` keeps `core` pure (`core-no-file-io`, `core-no-environment-access`: errors) and bans selecting a matplotlib backend at import time (`no-backend-selection-at-import`), because that is a global side effect.
- `silent_errors.yml` flags error handling that hides a failure: an `except` that only continues or returns `None`, `suppress(...)`, and a broad `except Exception` that never raises again. A failure must be handled where it can occur or raised with a specific error.

This page and the generated module list ([arch_module_view.txt](arch_module_view.txt), built by
`scripts/gen_module_view.py` from the import graph and the module docstrings) are kept true by
tests: `tests/contract/test_module_view_drift.py` fails when the module list differs from the code,
`tests/contract/test_architecture_doc_drift.py` fails when this page names a path that does not
exist or leaves out a layer, and `make map-sync` fails when a module is added or removed without
updating both in the same commit.

## Tests

- `tests/unit`: maths, schema, CLI, each adapter in isolation.
- `tests/integration`: report writer, scoring pipeline on fake ports.
- `tests/e2e`: `smoke`, `run_all` and the int4 demo against a tiny real Llama on CPU.
- `-m gpu` and `-m slow` mark runs that need a GPU or a public checkpoint download.
