---
ds_id: DS-001
status: Approved
implements: PRD-001
requirement_mappings:
  - {ref: "PRD-001 AC-1.1", design_sections: ["DS-001 Sec 3", "DS-001 DSN-1"], component: "DS-001 C-4"}
  - {ref: "PRD-001 AC-1.2", design_sections: ["DS-001 Sec 4", "DS-001 Sec 6"], component: "DS-001 C-1"}
  - {ref: "PRD-001 AC-2.1", design_sections: ["DS-001 Sec 3", "DS-001 DSN-2"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-2.3", design_sections: ["DS-001 Sec 3", "DS-001 DSN-3"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-2.2", design_sections: ["DS-001 Sec 3", "DS-001 DSN-2"], component: "DS-001 C-4"}
  - {ref: "PRD-001 AC-3.3", design_sections: ["DS-001 Sec 3"], component: "DS-001 C-4"}
  - {ref: "PRD-001 AC-3.1", design_sections: ["DS-001 Sec 4"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-3.2", design_sections: ["DS-001 Sec 3", "DS-001 DSN-5"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-4.1", design_sections: ["DS-001 Sec 3", "DS-001 Sec 3a"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-5.1", design_sections: ["DS-001 Sec 3"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-5.2", design_sections: ["DS-001 Sec 3"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-5.3", design_sections: ["DS-001 Sec 6"], component: "DS-001 C-6"}
  - {ref: "PRD-001 AC-6.1", design_sections: ["DS-001 Sec 3"], component: "DS-001 C-7"}
  - {ref: "PRD-001 AC-6.2", design_sections: ["DS-001 Sec 3"], component: "DS-001 C-7"}
  - {ref: "PRD-001 AC-6.3", design_sections: ["DS-001 Sec 4", "DS-001 Sec 3a"], component: "DS-001 C-7"}
components:
  - {id: C-1, name: RunConfigGate, responsibility: "parse and validate one run configuration and check that its inputs are reachable before any model loads"}
  - {id: C-2, name: ModelRunner, responsibility: "load a pinned checkpoint and return next-token log-probabilities for one token window"}
  - {id: C-3, name: TeacherCache, responsibility: "keep the reference's top-k log-probabilities and tail mass on disk so every quantized checkpoint is scored without reloading the reference"}
  - {id: C-4, name: DivergenceScorer, responsibility: "turn per-token divergence into means, top-1 agreement and perplexity change, each with a bootstrap interval, plus noise-floor multiples"}
  - {id: C-6, name: ResultStore, responsibility: "persist results with their revisions and environment, and render the report from the stored files only; the report renderer owns the within-noise label and prints one row per quantized checkpoint against the reference"}
  - {id: C-7, name: SelfTest, responsibility: "run the whole pipeline on a tiny CPU model to prove an install works"}
interfaces:
  - {name: ModelPort, kind: Protocol, signature: "load(ref: ModelRef) -> LoadedModel; raises ModelFilesMissing, GatedModel; forward_logprobs(model: LoadedModel, window: int64[ctx], batch_size: int) -> float32[ctx-1, vocab] returned on the CPU (the forward pass runs on the model's own device; the full-vocabulary tensor is reduced to top-k plus tail mass by C-3 and discarded); a repeat call does not change the loaded model (a design requirement: no test pins the model state, the smoke check only refuses a reference whose repeat scores differ); ctx is EvalProtocol.ctx (core/schema.py)"}
  - {name: CorpusPort, kind: Protocol, signature: "windows(corpus: CorpusRef, tokenizer_name: str, protocol: EvalProtocol; both types in core/schema.py) -> int64[n_windows, ctx]; same inputs give the same windows (cut_windows in adapters/corpus.py is a pure function of the token ids, ctx, stride and tokens; no random numbers)"}
  - {name: RunCommand, kind: CLI, signature: "run CONFIG --out DIR --cache DIR [--layers/--no-layers] [--dry-run] (cli/main.py:185-191); exit 0 with a report, non-zero with a one-line error for a PipelineError or a full disk (`_reported_errors`, cli/main.py:82-96); any other exception, such as a CUDA out-of-memory, re-raises with a traceback; a failed run leaves a failure note (FAILED.md)"}
  - {name: ReportCommand, kind: CLI, signature: "report RUN_DIR; reads stored files only and loads no model; idempotent; applies the within-noise label (C-6) when rendering"}
  - {name: SmokeCommand, kind: CLI, signature: "smoke [CONFIG] [--gpu] (cli/main.py:162); without a CONFIG: no GPU, no download, prints `smoke: ok` (cli/main.py:153) and exits 0; with a CONFIG it builds a real context, loads the reference and prints `ok: N positions, vocab V` (cli/main.py:176-179); a failed check ends in the one-line error and exit 1"}
  - {name: ListCommand, kind: CLI, signature: "list; prints the configurations"}
  - {name: RunAllCommand, kind: CLI, signature: "run-all; runs the suite of configurations"}
  - {name: DemoCommand, kind: CLI, signature: "demo; writes a report with per-layer views from a tiny CPU model"}
  - {name: ResultsFile, kind: schema, signature: "results.json carries a schema version; per-window scores in a parquet beside it"}
data_models:
  - {name: ResultsFile, stored_or_sent: true, on_shape_change: reject}
decisions:
  - id: DSN-1
    question: "what the quantized checkpoint is compared against"
    reversibility: type-1
    options:
      - {name: "KL divergence to the BF16 reference", wins_if: "the question is how much the output distribution moved"}
      - {name: "perplexity on the corpus as the comparison basis", wins_if: "only a coarse ranking is needed and the reference is unavailable"}
    chosen: "KL divergence to the BF16 reference"
    trade_offs: "needs the reference loaded once and its outputs cached; perplexity as the comparison basis loses because it hides distribution damage (source: PRD-001 Why the obvious alternative was rejected). Perplexity change and top-1 agreement are still reported as secondary columns with intervals (AC-1.1); they are not the basis of any comparison; reverse if only a coarse ranking is needed and no reference can be loaded (the second option's wins_if)"
  - id: DSN-2
    question: "how a divergence is judged large or small"
    reversibility: type-2
    options:
      - {name: "multiple of a measured A/A noise floor", wins_if: "the gap between checkpoints can be as small as the numerical difference a different batch composition produces"}
      - {name: "fixed threshold", wins_if: "one hardware and kernel stack is guaranteed"}
    chosen: "multiple of a measured A/A noise floor"
    trade_offs: "one extra reference scoring per corpus at a second batch size; a fixed threshold loses because it travels badly between machines. The measured floor is one batch-composition contrast (batch size 1 against 2) per corpus, not a general run-to-run noise bound and not a bit-reproducibility bound (AC-3.3); its own uncertainty is not propagated into the divisor of any floor multiple (the point estimate of `bootstrap_mean_ci`, the mean of the per-window divergence, is used, `app/run_eval.py`), but the within-noise label does use the floor's bootstrap upper bound (`adapters/report.py::noise_label` compares the score's lower bound with `floor.high`), a deliberately conservative threshold (the upper bound is larger than the point estimate, so more scores are labelled within noise); reverse if a fixed threshold is shown to transfer across the supported hardware (no such comparison exists)"
  - id: DSN-3
    question: "whether checkpoints are compared with one another"
    reversibility: type-1
    options:
      - {name: "no: every checkpoint is measured against the reference only and shown on its own row", wins_if: "the tool's job is to show how to run a recipe and measure one model, not to rank models"}
      - {name: "paired differences with p-values and a verdict per pair", wins_if: "readers want a ranking between checkpoints of one model and accept multiplicity risk"}
    chosen: "no comparison between checkpoints; each is scored against the reference only"
    trade_offs: "a reader cannot read a winner from the report, so they cannot be misled by a gap inside the noise; a reader who wants a ranking must compare the rows themselves, against each row's interval and noise-floor label; reverse only if a ranking becomes a product goal, which PRD-001 lists as a non-goal"
  - id: DSN-4
    question: "where the reference's outputs are kept"
    reversibility: type-2
    options:
      - {name: "top-k plus tail mass on disk", wins_if: "many checkpoints are scored against one reference and vocabularies are large"}
      - {name: "full logits in memory", wins_if: "one checkpoint is scored once and memory is ample"}
    chosen: "top-k plus tail mass on disk"
    trade_offs: "the tail beyond k is merged into one bucket floored at 1e-6, so KL is an approximation of the full value (k is `protocol.top_k`, 128 in the GPU configs): merging the tail into one bucket coarsens the distribution, so by the data-processing inequality the computed KL is a lower bound of the full-vocabulary KL (up to the 1e-6 floor), and it is tight when the tail mass is small; no numeric tail-mass threshold is defined; full logits lose on disk and memory size; reverse if a comparison against full logits shows the approximation too loose (no such comparison is implemented in the pipeline, so this reversal condition cannot be tested; `TAIL_FLOOR = 1e-6` in `core/scoring/divergence.py` is the bucket floor)"
  - id: DSN-5
    question: "what the report is rendered from"
    reversibility: type-2
    options:
      - {name: "stored results and per-window files only", wins_if: "the report must be rebuilt on a machine without a GPU (PRD-001 AC-3.2)"}
      - {name: "recompute on render", wins_if: "storage must stay minimal"}
    chosen: "stored results and per-window files only"
    trade_offs: "per-window rows are kept on disk; the report numbers come from results.json, and regeneration reads the per-window rows only to check that their mean KL matches it (`app/regenerate.py`); recomputing loses because it needs the models; reverse if storage cost becomes the limit"
failure_modes:
  - {interface: RunCommand, trigger: "invalid config, gated or missing checkpoint, unwritable output", detection: "validation before any model loads", behaviour: "one-line error, non-zero exit, no report", blast_radius: "that run only"}
  - {interface: RunCommand, trigger: "fewer than 30 windows per corpus (tokens, ctx and stride give too few for the bootstrap, MIN_SUBSETS = 30, core/scoring/bootstrap_ci.py)", detection: "RunConfig validator in core/schema.py, before any model loads", behaviour: "one-line error, non-zero exit, no report", blast_radius: "that run only"}
  - {interface: RunCommand, trigger: "an out-of-memory or NaN score mid-run", detection: "a raised exception (out-of-memory) or the finite-value guard (NaN)", behaviour: "failure note FAILED.md written, error re-raised", blast_radius: "that run only"}
  - {interface: RunCommand, trigger: "a cached reference shard does not match the run (identity fields, or the GDN kernel path it ran on: the gated delta-net kernels, `fla` or the torch fallback, recorded in the shard), or no cache exists when a checkpoint is scored", detection: "CacheMismatch or NoTeacherCache raised when the shard is read (adapters/teacher/teacher_cache.py); a shard is written to a temporary file and renamed, so a killed write leaves no shard to read", behaviour: "FAILED.md written, error re-raised; the CLI prints one line and exits 1 for a PipelineError or a full disk, any other exception such as a CUDA out-of-memory ends in a traceback; no number is published from the stale cache", blast_radius: "that run only"}
  - {interface: ModelPort, trigger: "checkpoint dtype differs from the protocol dtype", detection: "non-finite scores only (per-window finite guard in app/score_quant.py); a dtype mismatch that still gives finite scores is not detected and no dtype assertion is implemented", behaviour: "NaN subcase: run stops, no number published; finite-wrong-dtype subcase: numbers are published", blast_radius: "the checkpoint, not the others"}
  - {interface: ResultsFile, trigger: "per-window rows missing for a recorded quant and corpus, or their mean KL differs from results.json beyond the tolerance (relative 1e-6, `_REL_TOL` in app/regenerate.py)", detection: "consistency check at regeneration (app/regenerate.py)", behaviour: "rejected with a SchemaMismatch error", blast_radius: "the report command only"}
  - {interface: ResultsFile, trigger: "file of another schema version", detection: "version check on read", behaviour: "rejected with a SchemaMismatch error", blast_radius: "the report command only"}
nfr_mechanisms:
  - {nfr_id: NFR-1, mechanism: "the self-test uses a tiny model on the CPU and a small token set (2048 tokens, app/smoke.py), so its wall time is set by the model size and that fixed token set, not by any configured corpus; the PRD bound is 10 minutes on 4 CPU cores and no test measures it"}
dependencies: []
observability_hooks: []
testing_hooks: []
spawns: [ADR-0001, ADR-0002, ADR-0003, ADR-0004, ADR-0010]
verified_by: [TS-001]
---
# Evaluator design (DS-001)


## 1. Implements

PRD-001: quantized checkpoints are often compared by a single number that shows neither the measurement noise nor the damage to the output distribution. This design measures each checkpoint's loss against the BF16 reference and reports it with its uncertainty and a measured noise floor, so that a reader can judge whether the loss is larger than the noise.

## 2. AC coverage map

Component ids (C-1 to C-7) are stable references used by the other documents; the design has no C-5, and the ids are not renumbered.

| AC id | Design answer (section) |
|---|---|
| AC-1.1 | mean divergence, top-1 agreement and perplexity change, each with a bootstrap interval (C-4); KL is the comparison basis, perplexity a secondary column, Sec 3, DSN-1 |
| AC-1.2 | configuration gate before any load, Sec 4 and Sec 6 |
| AC-2.1 | the within-noise label is the lower bound of the divergence interval against the upper bound of the floor interval, in the report renderer (C-6, `adapters/report.py::noise_label`), DSN-2 |
| AC-2.2 | noise floor measured per corpus, divergence shown as its multiple, DSN-2 |
| AC-2.3 | each checkpoint has its own row against the reference; no comparison or ranking between checkpoints is computed or printed, DSN-3 |
| AC-3.1 | revisions and environment stored in the results file, Sec 4 |
| AC-3.2 | the report is rendered from stored files only (`results.json`, with `per_window.parquet` beside it checked for consistency), DSN-5 |
| AC-5.1 | every configured checkpoint is one row of the table whatever its numbers (`_table` iterates every quant, `adapters/report.py`), Sec 4 ResultsFile |
| AC-5.2 | a checkpoint whose loss is within the noise floor keeps its row, labelled within noise, Sec 3 |
| AC-5.3 | a failed run leaves `FAILED.md` and re-raises, Sec 6 row 2, C-6 and orchestration (`app/wiring.py`, `adapters/report.py`) |
| AC-6.1 | self-test pipeline run on a tiny CPU model, Sec 3a (C-7, `app/smoke.py`) and Sec 4 SmokeCommand |
| AC-6.2 | demo writes the same report with per-layer views, Sec 3a (C-7, `app/demo.py`) and Sec 4 DemoCommand; per-layer analysis is owned by DS-003 and also runs in `run` (`--layers/--no-layers`, default on, `cli/main.py`), so the demo's per-layer views and a default `run` come from one code path; whether default-on is acceptable is a DS-003 question and does not change what `demo` does |
| AC-6.3 | a failed smoke check ends in the one-line error and exit 1, Sec 4 SmokeCommand, Sec 3a smoke checks (C-7, `app/smoke.py`) |

## 3. Proposed design

The reference is scored once per corpus, and its top-k log-probabilities and tail mass go into a cache. Each quantized checkpoint is scored against that cache. To measure the noise floor, the reference is also scored a second time at a different batch size. All results are written to one results file, and the report is built from the stored results file (with the per-window parquet beside it) without loading any model.

```mermaid
flowchart LR
  user([user]) --> C1["C-1 RunConfigGate"]
  C1 --> C2["C-2 ModelRunner"]
  C2 --> C3["C-3 TeacherCache"]
  C3 --> C4["C-4 DivergenceScorer"]
  C2 -->|"A/A rescoring at batch size 2"| C4
  C4 --> C6["C-6 ResultStore"]
  user --> C7["C-7 SelfTest"]
  C7 -->|"whole pipeline on a tiny model"| C1
  C6 --> report([report])
```

## 3a. Layering and code map

Layers run `core <- adapters <- app <- cli`; the layer rules and enforced contracts are owned by [architecture.md](../architecture.md). Source lives under `src/llm_quantization_quality_eval/`.

| Component | Modules |
|---|---|
| C-1 RunConfigGate | `core/schema.py`, `adapters/config_loader.py`, `adapters/platform/preflight.py` |
| C-2 ModelRunner | `core/ports.py`, `adapters/hf_model.py` |
| C-3 TeacherCache | `adapters/teacher/teacher_cache.py`, `adapters/teacher/teacher_runner.py` (identity and key types in `core/scoring/judge_models.py`) |
| C-4 DivergenceScorer | `core/scoring/divergence.py`, `core/scoring/bootstrap_ci.py`, `core/stats.py`, `app/score_quant.py` |
| C-6 ResultStore | `core/results.py`, `adapters/results_store.py`, `adapters/per_window_store.py`, `adapters/report.py`, `app/regenerate.py` |
| C-7 SelfTest | `app/smoke.py`, `app/demo.py` (the demo builds its tiny quantized model with `adapters/quantize/*`) |
| Orchestration (no component) | `app/run_eval.py`, `app/run_all.py`, `app/wiring.py`, `app/context.py`, `app/logging_setup.py`, `cli/main.py` |
| Per-layer analysis (owned by DS-003) | `app/layer_views.py`, `app/layer_swap.py` |

The within-noise label (`noise_label`, `adapters/report.py`) lives in the report renderer and is owned by C-6. The report renderer also loads no model, and this is enforced: the import-linter contract "adapters are independent" (`pyproject.toml`) forbids `adapters/report.py` from importing `adapters/hf_model.py`, directly or indirectly.

The noise floor compares two scorings of the reference. The teacher cache holds the reference scored at batch size 1, and the A/A arm scores the same reference again at `AA_BATCH_SIZE = 2` (`app/eval_stages.py:81`). Quantized checkpoints are also scored at batch size 1 (the default of `score_windows` in `app/score_quant.py`), so the batch-size-1 side of the floor matches the scoring that the floor multiple divides. The floor is the mean of the per-window divergence between the two reference scorings, taken as the point estimate of `bootstrap_mean_ci`. That call also yields an interval. The divisor of a floor multiple does not use the interval, but the within-noise label does use its upper bound, `floor.high`. The divisor is the larger of the floor and 1e-7 nats (`FLOOR_RESOLUTION_NATS`, `app/run_eval.py`). A floor at or below that resolution means the two batch sizes took numerically indistinguishable kernel paths. It does not show that noise is zero on other hardware.

Overlapping windows are refused. `protocol.stride` has no default and must equal the context length (`EvalProtocol` in `core/schema.py` rejects a smaller stride), because overlapping windows are not independent and the bootstrap would give an interval that is too narrow. No block resampling is implemented.


## 4. Interfaces & data shapes

| Name | Kind | Shape |
|---|---|---|
| ModelPort | Protocol | load a pinned checkpoint; window to float32 log-probabilities returned on the CPU (the forward pass runs on the model's own device, so the A/A batch-size rescoring exercises the GPU kernels) |
| CorpusPort | Protocol | corpus reference and protocol to int64 token windows |
| RunCommand | CLI | config, output and cache directories; report or one-line error |
| ReportCommand | CLI | run directory in; report out; no GPU |
| SmokeCommand | CLI | optional config; four checks (no gated repo, reference log-probs finite, log-probs normalise within tolerance, a mini comparison with a finite KL above zero, `app/smoke.py`); pass line `smoke: ok` (config-less run) or `ok: N positions, vocab V` (with a CONFIG) and exit 0; a failed check ends in the one-line error and exit 1 |
| ListCommand, RunAllCommand | CLI | `list` prints the configurations; `run-all` runs the suite |
| DemoCommand | CLI | no inputs; report with per-layer views |
| ResultsFile | schema | revisions, environment, per-corpus scores with intervals, floors, caveats; every window's scores are in `per_window.parquet` beside it (C-6, `adapters/per_window_store.py`, read by `app/regenerate.py`); a different `schema_version` (core/results.py) or any content that fails validation is rejected as `SchemaMismatch`; the check is on the version number and field validation, not on a separate shape signature |

## 5. Decisions

DSN-1 what the quantized checkpoint is compared against: Pick KL divergence to the BF16 reference because perplexity hides distribution damage. -> ADR-0001
DSN-2 how a divergence is judged large or small: Pick multiple of a measured A/A noise floor (one batch-composition contrast) because numerical noise can match the gap. -> ADR-0002
DSN-3 whether checkpoints are compared with one another: Pick no, because the tool measures each checkpoint against the reference and shows how to run a recipe;
DSN-4 where the reference's outputs are kept: Pick top-k plus tail mass on disk because many checkpoints share one reference.
DSN-5 what the report is rendered from: Pick stored files only because the report must rebuild without a GPU.
Checkpoints are public (a Hugging Face repository that is not gated, ADR-0003) and pinned by revision; the evaluator never quantizes a model for a published number: no alternative survives (ADR-0003). Enforcement is partial: the 40-hex revision pin is a schema check (`_SHA_RE`, `core/schema.py`; `test_unpinned_revision_is_refused`, `tests/unit/test_schema.py`) and the gated flag is tested (`check_gated`; `test_check_repo_access_passes_a_gated_refusal_through`, `tests/unit/test_wiring.py`); "public" beyond that and "no quantizer in a published row" are conventions with no code gate (ADR-0003). The demo is the one place a model is quantized: it builds a tiny quantized model with `adapters/quantize/*` solely to exercise the pipeline, and that model's output is not a published number.

## 6. Failure modes

| Interface | Trigger | Detection | Behaviour | Blast radius |
|---|---|---|---|---|
| RunCommand | invalid config, gated checkpoint, unwritable output | validation before any load | one-line error, non-zero exit, no report | that run |
| RunCommand | fewer than 30 windows per corpus (`MIN_SUBSETS`; the bootstrap raises `TooFewSubsets`) | `RunConfig` validator, `core/schema.py`, before any load | one-line error, non-zero exit, no report | that run |
| RunCommand | out-of-memory or NaN mid-run | raised exception or finite-value guard | failure note `FAILED.md` written, error re-raised | that run |
| RunCommand | cached reference shard does not match the run (identity fields or GDN kernel path), or no cache exists | `CacheMismatch` or `NoTeacherCache` when the shard is read; a shard is written to a temporary file and renamed, so a partial write is never read | `FAILED.md` written, error re-raised; one-line error and exit 1 only for a PipelineError or a full disk, otherwise a traceback | that run |
| ModelPort | checkpoint dtype differs from protocol dtype | non-finite scores only (per-window finite guard, `app/score_quant.py`); a mismatch that still gives finite scores is not detected and no dtype assertion is implemented (tracked gap) | NaN subcase: run stops, no number published; finite subcase: numbers are published | the checkpoint |
| SmokeCommand | a smoke check fails (non-finite or unnormalised log-probs, a zero or non-finite mini KL) | exception in `app/smoke.py` | one-line error, exit 1 | the install check |
| ResultsFile | other schema version | version check on read | rejected | report command |
| ResultsFile | per-window rows missing, or their mean KL differs from results.json beyond tolerance (relative 1e-6) | consistency check in `app/regenerate.py` (the reproducibility check behind AC-3.2) | rejected as `SchemaMismatch` | report command |

Failure path: A run fails.

```mermaid
sequenceDiagram
    participant CLI as qeval run
    participant W as wiring.run_and_write
    participant R as run_report
    participant F as write_failed_report
    CLI->>W: config, context, out dir
    W->>R: run the comparison
    R--xW: error
    W->>F: write FAILED.md with the error
    W--xCLI: re-raise, one error line, exit 1
```

## 7. Cross-cutting

| NFR (PRD id) | Mechanism | Where measured |
|---|---|---|
| NFR-1 | tiny CPU model and a small token set for the self-test; PRD bound is 10 minutes on 4 CPU cores | not measured: no test records smoke wall time (PRD verified_by: completion only) |

## 8. Risks & assumptions

Closes by: code = a code change, test = a verifying test, decision = a design decision, doc = a document edit.

| Item | Owner | Blocking? | Resolve-by | Closes by |
|---|---|---|---|---|
| Noise floor is one batch-size contrast (1 vs 2) per corpus; its uncertainty is not propagated into the divisor of any floor multiple (point estimate), while the within-noise label compares against the floor's upper bound (`floor.high`) | maintainers | no | open | decision |
| PRD-001 FR-2 does not state the floor-uncertainty distinction above (divisor uses the point estimate, label uses the upper bound); cross-check at the next PRD revision | maintainers | no | open | doc |
| Finite-valued dtype mismatch is undetected (no dtype assertion in `ModelPort.load`) | maintainers | no | open | code |
| DSN-4 reversal condition testable: `exact_windows` scores the first windows with full logits and the report prints top-k KL, exact KL and the gap | maintainers | no | closed | decision |
| AC-3.3 and NFR-1 are checked by review | maintainers | no | TS-001 | test |
| ADR-0001, ADR-0002, ADR-0003 and ADR-0004 spec files may say `implements: PRD-002` while this DS (PRD-001) spawns them | maintainers | no | open | doc |

## 9. Boundaries -- NOT touched

Checkpoint production (the tool never quantizes); the model hubs' formats; the user's machine configuration.

## 10. Spawned: ADR-0001, ADR-0002, ADR-0003, ADR-0004, ADR-0010

DS-002 (measurement), DS-003 (layer analysis), DS-004 (reporting) and DS-005 (CLI and operations) refine and specify parts of this design. This document is the umbrella: Sec 2 gives the design answer per AC at the level of component and decision, and DS-002..005 carry the mechanism detail. Where they differ, the child document that describes the code governs.

## Source cross-references

Docstrings cite component and decision numbers that differ from this document: core/platform/errors.py cites "DS-001 C-12", but this document has components C-1 to C-7 only. Other docstrings cite "DS-003" with measurement-design numbering (see DS-002, Source cross-references). The docstrings have not been updated.
