---
ds_id: DS-005
status: Approved
implements: PRD-005
requirement_mappings:
  - {ref: "PRD-005 AC-1.1", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-1"}
  - {ref: "PRD-005 AC-1.3", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-1"}
  - {ref: "PRD-005 AC-3.6", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-2 (run_suite gate-checks every repo of every configuration before the first smoke loads a model, app/run_all.py, so no run folder is created; check_repos visits a configuration's repos in order, reference first, through an ordered dict.fromkeys, app/smoke.py, so the first gated repo is the one named; tests/integration/test_cli_operations.py asserts no run folder and no model load)"}
  - {ref: "PRD-005 AC-10.5", design_sections: ["DS-005 DSN-4"], component: "DS-005 C-6 (Click usage text, exit code 2)"}
  - {ref: "PRD-005 AC-10.6", design_sections: ["DS-005 DSN-4", "DS-005 Sec 6"], component: "DS-005 C-6 (ENOSPC mapped to one line naming the file and the fix, cli/main.py)"}
  - {ref: "PRD-005 AC-1.2", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-1"}
  - {ref: "PRD-005 AC-3.1", design_sections: ["DS-005 C-2"], component: "DS-005 C-2"}
  - {ref: "PRD-005 AC-3.2", design_sections: ["DS-005 C-2"], component: "DS-005 C-2"}
  - {ref: "PRD-005 AC-3.3", design_sections: ["DS-005 C-2"], component: "DS-005 C-2"}
  - {ref: "PRD-005 AC-3.4", design_sections: ["DS-005 C-2"], component: "DS-005 C-2"}
  - {ref: "PRD-005 AC-3.5", design_sections: ["DS-005 C-2"], component: "DS-005 C-2"}
  - {ref: "PRD-005 AC-3.7", design_sections: ["DS-005 C-2", "DS-005 Sec 6"], component: "DS-005 C-2 (SuiteFailed names the failed configurations and the count, app/run_all.py)"}
  - {ref: "PRD-005 AC-3.8", design_sections: ["DS-005 Sec 6", "DS-005 Sec 8"], component: "DS-005 C-2"}
  - {ref: "PRD-005 AC-5.1", design_sections: ["DS-005 DSN-2"], component: "DS-005 C-3"}
  - {ref: "PRD-005 AC-5.2", design_sections: ["DS-005 DSN-2"], component: "DS-005 C-3"}
  - {ref: "PRD-005 AC-5.3", design_sections: ["DS-005 DSN-2"], component: "DS-005 C-3"}
  - {ref: "PRD-005 AC-6.1", design_sections: ["DS-005 DSN-2"], component: "DS-005 C-3"}
  - {ref: "PRD-005 AC-6.2", design_sections: ["DS-005 DSN-2"], component: "DS-005 C-3"}
  - {ref: "PRD-005 AC-6.3", design_sections: ["DS-005 DSN-2"], component: "DS-005 C-3"}
  - {ref: "PRD-005 AC-6.4", design_sections: ["DS-005 DSN-2"], component: "DS-005 C-3"}
  - {ref: "PRD-005 AC-7.1", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-4"}
  - {ref: "PRD-005 AC-7.2", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-4"}
  - {ref: "PRD-005 AC-8.1", design_sections: ["DS-005 DSN-3"], component: "DS-005 C-5"}
  - {ref: "PRD-005 AC-8.2", design_sections: ["DS-005 DSN-3"], component: "DS-005 C-5"}
  - {ref: "PRD-005 AC-8.3", design_sections: ["DS-005 DSN-3"], component: "DS-005 C-5"}
  - {ref: "PRD-005 AC-8.4", design_sections: ["DS-005 DSN-3"], component: "DS-005 C-5"}
  - {ref: "PRD-005 AC-8.5", design_sections: ["DS-005 DSN-3"], component: "DS-005 C-5"}
  - {ref: "PRD-005 AC-8.6", design_sections: ["DS-005 DSN-3"], component: "DS-005 C-5"}
  - {ref: "PRD-005 AC-9.1", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-1 (the dry run skips prepare_dirs and prints the GPU line and render_plan, app/plan.py; nothing is loaded or written)"}
  - {ref: "PRD-005 AC-9.2", design_sections: ["DS-005 Sec 3"], component: "DS-001 C-3 teacher cache (the free-room check before the cache is written, adapters/teacher/teacher_runner.py); DS-005 only triggers it through run"}
  - {ref: "PRD-005 AC-10.1", design_sections: ["DS-005 DSN-4"], component: "DS-005 C-6"}
  - {ref: "PRD-005 AC-10.2", design_sections: ["DS-005 DSN-4"], component: "DS-005 C-6"}
  - {ref: "PRD-005 AC-10.3", design_sections: ["DS-005 DSN-4"], component: "DS-005 C-6"}
  - {ref: "PRD-005 AC-10.4", design_sections: ["DS-005 DSN-4"], component: "DS-005 C-6"}
  - {ref: "PRD-005 AC-11.1", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-7"}
  - {ref: "PRD-005 AC-11.2", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-7"}
  - {ref: "PRD-005 AC-12.1", design_sections: ["DS-005 Sec 3"], component: "DS-005 C-7"}
  - {ref: "PRD-005 AC-13.1", design_sections: ["DS-005 Sec 8"], component: "DS-005 C-7"}
  - {ref: "PRD-005 AC-13.2", design_sections: ["DS-005 Sec 8"], component: "DS-005 C-7"}
components:
  - {id: C-1, name: RunCommand, responsibility: "`qeval run` (cli/main.py): prepare_dirs (skipped in a dry run), load_config, check_repos over every repo of the configuration before any model work, then build_context (the GPU check, C-5) and run_and_write; `--dry-run` prints the GPU line and the plan (app/plan.py) and loads and writes nothing"}
  - {id: C-2, name: SuiteCommand, responsibility: "run_suite (app/run_all.py): gate-check every repo of every configuration (check_repos), then smoke every configuration (the smoke loads the reference and scores one window per configuration, so its cost grows with the suite size, and no quant is loaded or scored by it: a broken quant is not caught up front); run_all refuses duplicate names (ValueError), build_suite_context refuses configurations that load models in different dtypes (ConfigError, wiring.py; one shared context serves the suite); a configuration is skipped when `_is_finished` finds results.json with a config equal to the whole RunConfig and every required output (verify_written, DS-004 C-1); a results.json of another schema raises SchemaMismatch, so that configuration fails and its folder is kept; PipelineError, ValueError, OSError and RuntimeError of one configuration are logged and the next one runs; the index is written in a finally block, so it is written even when another exception aborts the suite (AC-3.8); then SuiteFailed (exit 1) names the failed configurations and the count. No per-configuration summary line and no stop-at-first-failure option"}
  - {id: C-3, name: SelfTest, responsibility: "CPU checks of the zero, above-zero, validation and report conditions (`smoke` without a config, cli/main.py); with a config, `smoke` gate-checks every repo, loads the reference and checks one window (app/smoke.py); `--gpu` then adds one 2k-token comparison of the first quant (`smoke_comparison`, app/smoke.py), the only pre-run check that loads a quant"}
  - {id: C-4, name: DemoCommand, responsibility: "score a locally rounded int4 copy of the reference and write a report with layer views; the dry run gate-checks the repos, a full run meets a gated reference at model load (HfModel.load) and reaches the GPU check only through build_context"}
  - {id: C-5, name: EarlyChecks, responsibility: "prepare_dirs and ensure_writable_dir (app/wiring.py, adapters/platform/preflight.py) for the output and cache folders; check_repos and check_repo_access (app/smoke.py, app/wiring.py) for gated repos; check_gpu (adapters/platform/gpu_check.py) through pick_device when a context is built and through describe_gpu in the run and run-all dry runs; check_resources (app/wiring.py, adapters/platform/resources.py) before any download in run and run-all, dry or not: free disk in the Hub cache against the snapshot files missing from the cache (sizes from the Hub metadata) and a card whose total memory is below the recipe's [hardware] vram_gib refuse with the gap in GiB (a dry run reports them and goes on), while free VRAM or available RAM below the measured peak only warns"}
  - {id: C-6, name: ExitMapper, responsibility: "_reported_errors context manager (cli/main.py) catches PipelineError (errors.py) and an OSError for a full disk (errno ENOSPC), prints one line, exits 1; any other OSError is re-raised with its traceback; used by every command (cli/main.py); Click gives exit code 2 for unusable arguments"}
  - {id: C-7, name: ListAndReport, responsibility: "`qeval list` prints one detail line per configuration in a folder (reference, quants, corpora) or `suite of ...`, via describe_configs (app/catalog.py:39-50); a missing folder is a ConfigError, exit 1; `qeval report` regenerates report.md from results.json and per_window.parquet without a GPU (app/regenerate.py); neither calls prepare_dirs"}
interfaces:
  - {name: Typer commands, kind: functions, signature: "cli/main.py: run, run-all, smoke, demo, list, report return None and signal failure by typer.Exit(1); exit 0 on success, 1 on a recognized failure, 2 on unusable arguments (Click)"}
  - {name: prepare_dirs and check_repo_access, kind: functions, signature: "app/wiring.py: prepare_dirs(out_dir | None, cache_root) and check_repo_access(repo_id); raise ConfigError or GatedModel naming the folder or model"}
  - {name: pick_device and describe_gpu, kind: functions, signature: "app/wiring.py, no arguments: pick_device() returns 'cuda' or 'cpu'; describe_gpu() returns the dry run's one GPU line; both raise GpuUnusable naming the fix when a GPU is present but unusable"}
data_models: []
decisions:
  - id: DSN-2
    question: "what the self-test decides on"
    reversibility: type-2
    options:
      - {name: "scored numbers and file checks on a tiny model", wins_if: "a failing check must be able to fail the command"}
      - {name: "only that the command ran", wins_if: "nothing else can be checked on CPU"}
    chosen: "scored numbers and file checks on a tiny model"
    trade_offs: "the reference against itself must be zero and a quant above zero; running only loses because a broken scorer would pass. The checks are invariants, not known-good values, so a scorer that returns a constant fails one of the two; a scorer wrong by a plausible amount would pass"
  - id: DSN-3
    question: "when the early checks run"
    reversibility: type-2
    options:
      - {name: "before any model work, in every command", wins_if: "a late failure wastes GPU time"}
      - {name: "when a step first needs the resource", wins_if: "a check needs the resource it checks"}
      - {name: "before model work in every command that reads a configuration first (run, run-all, smoke, the demo dry run); a full demo run when the model loads", wins_if: "the check needs a repo list that a command has before model work"}
    chosen: "before model work in every command that reads a configuration first (run, run-all, smoke, the demo dry run); a full demo run when the model loads"
    trade_offs: "folder writability is checked before model work only in the commands that call prepare_dirs (run, run-all, smoke, demo; not list or report); the gated-model check runs over every repo before any model loads in run (cli/main.py), smoke (app/smoke.py) and run-all, which checks every configuration before the first smoke (app/run_all.py); a full demo run meets a gated reference at model load (HfModel.load calls check_gated before snapshot_download), which costs no download; the suite smoke loads and scores only the reference, so it costs one reference load and one scored window per configuration and does not catch a quant that is reachable but will not load"
  - id: DSN-4
    question: "how failures end a command"
    reversibility: type-2
    options:
      - {name: "recognized errors give status 1 and one error line; others show their trace", wins_if: "users need a short cause but developers need the trace for bugs"}
      - {name: "every error shows a trace", wins_if: "users are developers"}
    chosen: "recognized errors give status 1 and one error line; others show their trace"
    trade_offs: "an unrecognized failure is never hidden; FAILED.md (written by run_and_write on any Exception, adapters/report.py) keeps the trace for run; the suite path logs via _LOG.exception and writes no note itself"
failure_modes:
  - {interface: prepare_dirs, trigger: "output or cache folder not writable", detection: "ensure_writable_dir (preflight.py) before any model work", behaviour: "ConfigError, status 1 and one error line naming the folder", blast_radius: "that command"}
  - {interface: check_gated, trigger: "Hub unreachable or repo missing", detection: "the Hub lookup fails (adapters/hf_model.py)", behaviour: "ConfigError, status 1 and one line naming the repo", blast_radius: "that command"}
  - {interface: pick_device, trigger: "a GPU is present but unusable (driver older than R580, torch not built for CUDA 13 or unable to reach the card, compute capability below 7.5, a failed first kernel)", detection: "check_gpu (adapters/platform/gpu_check.py) when the context is built, and in the run and run-all dry runs, before any download", behaviour: "GpuUnusable, status 1 and one line naming the fix; no GPU, or every GPU hidden by CUDA_VISIBLE_DEVICES, runs on the CPU", blast_radius: "that command"}
  - {interface: HfCorpus, trigger: "Hub unreachable while a corpus streams (offline mode, no network)", detection: "ConnectionError (no network), or DatasetNotFoundError (HF_HUB_OFFLINE with the corpus not cached), caught around the stream (adapters/corpus.py)", behaviour: "ConfigError, status 1 and one line naming the dataset", blast_radius: "that command"}
  - {interface: Typer commands, trigger: "disk full (ENOSPC) in any command", detection: "OSError with errno ENOSPC in _reported_errors (cli/main.py)", behaviour: "status 1 and one line naming the file and the fix; any other OSError is re-raised with its traceback; inside run-all, run_suite catches a configuration's OSError first, so a full disk there is that configuration's failure (SuiteFailed at the end)", blast_radius: "that command"}
  - {interface: check_repo_access, trigger: "a gated model named", detection: "before any model loads in run, smoke, run-all (every configuration first) and the demo dry run (app/smoke.py, app/run_all.py, cli/main.py); at model load in a full demo run (adapters/hf_model.py)", behaviour: "GatedModel, status 1 and one line", blast_radius: "that command"}
  - {interface: run_suite, trigger: "one configuration of a suite fails with PipelineError, ValueError, OSError or RuntimeError", detection: "except at app/run_all.py", behaviour: "logged, next configuration runs; the index is written and SuiteFailed (exit 1) names the failures", blast_radius: "that configuration"}
  - {interface: run_suite, trigger: "any other exception (AC-3.8)", detection: "uncaught by the per-configuration except", behaviour: "suite aborts, later configurations do not run; the finally block still writes the index of the finished runs", blast_radius: "the suite"}
  - {interface: run_suite, trigger: "the index write itself fails with an OSError (not ENOSPC)", detection: "write_index in the finally block (app/run_all.py)", behaviour: "that OSError replaces SuiteFailed or the aborting exception and shows its traceback", blast_radius: "the suite"}
  - {interface: run_suite, trigger: "a gated repo or a failed smoke of any configuration", detection: "GatedModel from the gate pass over every configuration, or ConfigError from smoke (app/smoke.py; SmokeFailed is raised only by the demo self-check, app/demo.py)", behaviour: "the suite stops before any run", blast_radius: "the suite"}
  - {interface: run_suite, trigger: "results.json of another schema version in a run folder", detection: "SchemaMismatch from load_results in `_is_finished`, caught as a PipelineError", behaviour: "that configuration fails and its folder is kept; SuiteFailed names it", blast_radius: "that configuration"}
  - {interface: run_suite, trigger: "a run killed or failed after results.json was written", detection: "`_is_finished` sees a valid results.json with an equal config but `verify_written` finds report.md or per_window.parquet missing", behaviour: "the folder is re-run; with layer views on (the default) a run lacking layers.csv is re-run too (`_is_finished`, app/run_all.py:37-38); it is skipped only when layer views are off", blast_radius: "that run folder"}
  - {interface: run_and_write, trigger: "interrupted run (KeyboardInterrupt)", detection: "only Exception is caught", behaviour: "no FAILED.md is written", blast_radius: "that run"}
  - {interface: Typer commands, trigger: "unusable arguments", detection: "Click parser", behaviour: "exit code 2 with usage text", blast_radius: "that command"}
nfr_mechanisms:
  - {nfr_id: NFR-1, mechanism: "the self-test runs the demo config packaged with qeval (llm_quantization_quality_eval/configs/demo-cpu.toml, read through importlib.resources, cli/main.py) on the CPU in a temporary folder, so it works from any directory and from an installed wheel; the e2e tests time the pipeline on a tiny Llama, the wall time with the real model is a release check"}
  - {nfr_id: NFR-2, mechanism: "the demo rounds a small local reference to int4 itself (app/demo.py), so it needs no quantized download; the wall time with the real model is a release check, as for NFR-1"}
dependencies: ["DS-004 report and index writers", "Hugging Face hub (check_repo_access)"]
observability_hooks: ["--log-level and --log-file (cli/main.py, app/logging_setup.py)", "FAILED.md and INDEX.md"]
testing_hooks: ["TS-005"]
spawns: [ADR-0008, ADR-0011]
verified_by: [TS-005]
---
# Command line design (DS-005)

## 1. Implements

PRD-005: one install and one command lead to a report. Checks run before any work starts, exits are clear, and a suite runner is included.

## 2. AC coverage map

| AC id | Design answer (section) |
|---|---|
| AC-1.1 to AC-1.3 | run command, configuration file path, C-1 |
| AC-3.1 to AC-3.5 | suite command, C-2 |
| AC-3.6 | every configuration's repos are gate-checked before the first smoke, C-2 |
| AC-3.7 | SuiteFailed names the failed configurations and the count, C-2 |
| AC-3.8 | any other exception aborts the suite; the finally block still writes the index, C-2, Sec 6 |
| AC-5.1 to AC-6.4 | self-test, C-3, DSN-2 |
| AC-7.1, AC-7.2 | demo command, Sec 3 |
| AC-8.1 to AC-8.6 | early checks, C-5, DSN-3 |
| AC-9.1 | dry run, C-1 |
| AC-9.2 | teacher cache free-room check (DS-001 C-3), triggered by C-1 |
| AC-10.1 to AC-10.4 | exit mapper, DSN-4 |
| AC-10.5 | Click usage text and exit code 2, C-6, DSN-4 |
| AC-10.6 | a full disk is one error line, C-6, Sec 6 |
| AC-11.1, AC-11.2, AC-12.1 | list and report commands, C-7 |
| AC-13.1, AC-13.2 | richer list and help examples, Sec 8 |

## 3. Proposed design

cli/main.py reaches the library through app/wiring.py for context, configuration, folders and gating, and imports app.demo, app.regenerate, app.run_all and app.smoke directly. Folder preparation runs first for run, run-all, smoke and demo (list and report do not call prepare_dirs). Then the command runs. For every command, list and report included, _reported_errors turns a recognized failure into a status and one line.

```mermaid
flowchart LR
  argv([arguments]) --> W["app/wiring.py: prepare_dirs"]
  W --> C1["C-1 RunCommand"]
  W --> C2["C-2 SuiteCommand"]
  W --> C3["C-3 SelfTest"]
  W --> C4["C-4 DemoCommand"]
  C2 -->|"smoke checks of every configuration first (same function as C-3)"| C3
  C1 --> C6["C-6 ExitMapper"]
  C2 --> C6
  C3 --> C6
  C4 --> C6
  argv -->|"no prepare_dirs"| C7["C-7 list and report"]
  C7 --> C6
```

## 4. Interfaces & data shapes

| Name | Kind | Shape |
|---|---|---|
| Typer commands | functions | arguments in; None out, typer.Exit(1) on a recognized failure (PipelineError subclasses, core/platform/errors.py), Click exit 2 on bad arguments |
| prepare_dirs, check_repo_access | functions | folders or repo id in; ConfigError or GatedModel naming it |
| pick_device, describe_gpu | functions | nothing in; device or GPU line out; GpuUnusable naming the fix |

## 5. Decisions

DSN-1 retired: the model-id run form is not built and is listed in Sec 8; the id is kept unused so DSN-2 to DSN-4 keep their numbers.
DSN-2 self-test decision: Pick scored numbers and file checks because a broken scorer must fail it.
DSN-3 early checks: Pick the hybrid: every command that reads a configuration first gate-checks it before model work; only a full demo run meets a gated reference at model load.
DSN-4 failure exit: Pick status 1 with one line for recognized errors because users need the cause, not a trace.

## 6. Failure modes

| Interface | Trigger | Detection | Behaviour | Blast radius |
|---|---|---|---|---|
| prepare_dirs | unwritable folder | ensure_writable_dir | status 1, one error line | that command |
| check_repo_access | gated model | before any model loads in run, smoke, run-all (every configuration first) and the demo dry run; at load in a full demo run | status 1, one error line | that command |
| check_gated | Hub unreachable or repo missing | the Hub lookup fails | ConfigError, status 1, one error line naming the repo | that command |
| pick_device | GPU present but unusable | check_gpu before any download, also in dry runs | status 1, one line naming the fix | that command |
| HfCorpus | Hub unreachable while a corpus streams (offline mode, no network) | ConnectionError, or DatasetNotFoundError when offline and not cached, around the stream | ConfigError, status 1, one line naming the dataset | that command |
| Typer commands | disk full (ENOSPC) | OSError with errno ENOSPC at the command boundary | status 1, one line naming the file and the fix; any other OSError keeps its traceback; in run-all it is that configuration's failure | that command |
| run_suite | a configuration fails with PipelineError (ConfigError included), ValueError, OSError or RuntimeError | caught exceptions (run_all.py) | logged, continue, SuiteFailed at the end | that configuration |
| run_suite | uncaught exception (AC-3.8) | none in the per-configuration except | suite aborts; the finally block writes the index of the finished runs | the suite |
| run_suite | the index write fails with an OSError (not ENOSPC) | write_index in the finally block | that OSError replaces the suite's own outcome and shows its traceback | the suite |
| run_suite | a configuration of a suite of three, two of which fail (AC-3.7) | except at run_all.py | SuiteFailed (exit 1) names both and the count, "2 of 3" (run_all.py) | those configurations |
| run_suite | a run killed or failed after results.json was written | `_is_finished` checks results.json, an equal config and the required outputs (report.md, results.json, per_window.parquet) | re-run when a required output is missing; with layer views on (the default) a run lacking layers.csv is re-run (app/run_all.py:37-38); it is skipped only when layer views are off | that run folder |
| run_suite | a gated model or failed smoke of any configuration | gate pass over every configuration, then the smoke loop, before any run (run_all.py; GatedModel or ConfigError, not SmokeFailed) | suite stops before any model loads (gated) or before any run folder is created (smoke); the message names the repo, not the configuration | the suite |
| run_suite | results.json of another schema version in a run folder | SchemaMismatch from `_is_finished`, caught as a PipelineError (run_all.py) | that configuration fails and its folder is kept; SuiteFailed names it | that configuration |
| run_and_write | interrupted run (KeyboardInterrupt) | only Exception is caught | no FAILED.md is written, the interrupt propagates | that run |
| Typer commands | unusable arguments | Click | exit 2 with usage | that command |
| list | the directory is missing | `describe_configs` raises ConfigError "<dir>: not a directory" (app/catalog.py:41-42) | one error line, exit 1 | that command |

Failure path: One configuration of a suite fails.

```mermaid
sequenceDiagram
    participant S as run_suite
    participant C1 as config A
    participant C2 as config B
    S->>C1: run
    C1--xS: PipelineError, ValueError, OSError or RuntimeError
    S->>S: log it and continue
    S->>C2: run
    C2-->>S: report written
    S--xS: SuiteFailed at the end, names config A
```

## 7. Cross-cutting

| NFR (PRD id) | Mechanism | Measurement status |
|---|---|---|
| NFR-1 | the self-test reads the packaged demo config (importlib.resources) and runs on the CPU in a temporary folder | pipeline timed on a tiny Llama in tests/e2e; real-model wall time on 4 cores is a release check |
| NFR-2 | the demo rounds a small local reference to int4 itself, no quantized download | as NFR-1 |

## 8. Risks & assumptions

| Item | Owner | Blocking? | Resolve-by |
|---|---|---|---|
| The suite smoke loads and scores only the reference, one load per configuration, so a quant that is reachable but will not load is found only in its run | DS-005 C-2 | no | open (accepted: `smoke --gpu` loads the first quant) |
| An OSError from the index write in run_suite's finally block replaces the suite's outcome | DS-005 C-2 | no | open (accepted: ENOSPC still gives one line) |
| `_is_finished` does not check the optional layer views (DS-004 C-1): a run missing only those is skipped | DS-005 C-2 | no | open (accepted) |
| The self-test and demo once worked only from the repository root | DS-005 C-3, C-4 | no | closed: both read the demo config packaged with qeval (importlib.resources, cli/main.py) |
| Hub unreachable or repo missing in check_gated once gave a traceback | DS-005 C-5 | no | closed: ConfigError naming the repo (adapters/hf_model.py), Sec 6 |
| Argument-only (model-id) run form, formerly DSN-1: build the same validated configuration from ids and options so one code path serves both entry points (no PRD-005 AC asks for it) | DS-005 C-1 | no | open |

## 9. Boundaries -- NOT touched

Measurement, layer analysis, report content. FAILED.md and INDEX.md are produced by DS-004 code; this DS only triggers them on the failure path.

## 10. Spawned: ADR-0008, ADR-0011
