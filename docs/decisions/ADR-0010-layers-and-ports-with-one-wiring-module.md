# ADR-0010: Four layers, ports in core, and one wiring module

## Context and problem statement
The pipeline touches Hugging Face models, safetensors, parquet, the GPU and the shell, but its scoring maths must be testable without any of them. Without a rule, adapters import each other and the CLI reaches into implementation details, and the tiny-model CPU tests stop being possible.

## Considered options
- A. A flat package: fewer modules and no indirection, and the quickest to write; the cost is that the maths ends up importing torch loaders and file code, so it cannot be tested without them.
- B. Layers `core <- adapters <- app <- cli` with ports in core and one composition module (chosen).

## Decision
We will use option B and enforce it with tools, not review.

- `core` imports nothing outward and does no file I/O or environment reads (semgrep). `core/ports.py` defines `ModelPort` (`load`, `forward_logprobs`) and `CorpusPort` (`windows`) as `Protocol`s plus the `LoadedModel` dataclass.
- `adapters` implement ports and do not import each other; `adapters.analysis` and `adapters.platform` are bases they may share. `app` holds the use cases (`run_eval`, `smoke`, `layer_swap`, `regenerate`, and so on); `cli` reaches adapters only through `app/wiring.py`.
- `pyproject.toml` carries five import-linter contracts: the layer order, adapter independence, `adapters.analysis` as a base, `adapters.platform` as a base, and cli reaching adapters only through `app.wiring`. `nice -n 19 make check` runs them. These contracts enforce the layer order and the wiring boundary, not the port pattern itself: that `app` receives models and corpora as ports and not as concrete adapters is kept by convention and by the CPU tests that pass fakes.
- Models and corpora enter app code only as ports, so tests pass a tiny Llama or a fake and the same pipeline runs end to end on CPU.

## Consequences
- The e2e, integration and demo paths run without a GPU or network.
- A new adapter changes `wiring.py` and nothing above it.
- A cross-adapter shortcut fails the gate instead of reaching review.

## Confirmation
- `tests/unit/test_wiring.py` -- the composition root builds the ports.
- `make check` import-linter contracts in `pyproject.toml` (five contracts).
- `tests/e2e` -- the pipeline on a tiny Llama on CPU.
Run: `nice -n 19 make check`.
