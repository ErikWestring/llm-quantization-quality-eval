---
id: TS-005
status: Approved
owner: maintainers
verifies: PRD-005
---
# Test strategy: CLI and operations (TS-005)

## 1. Scope
In: every acceptance criterion and NFR of the parent PRD, through the public entry points and the stored files. Not: the model libraries, the dataset libraries and the plotting library. Mocks only at the model port and the corpus port; everything else is real (no clock seam exists in `src/` or `tests/`).

## 2. Risk analysis
| Failure mode | Tier | Why it matters |
|---|---|---|
| output or cache folder not writable, or a gated model named | 3 | status 1 and one error line naming the folder or model; red under AC-8.1 for `run` and `demo`, AC-3.6 for `suite` and AC-8.4 for `smoke` |
| one configuration of a suite fails | 3 | failure noted, the next configuration always runs; red under AC-3.3 |
| unusable arguments | 3 | non-zero status with usage text; AC-10.3 covers a missing config file and AC-10.5 an undefined option |

## 3. Levels + responsibilities
| Component (DS) | Level | Mocks |
|---|---|---|
| C-1 RunCommand | integration through the CLI, fake ports | fake model port only |
| C-2 SuiteCommand | integration through the CLI, fake ports | fake model port only |
| C-3 SelfTest | integration with fake ports; e2e on a real tiny Llama on CPU (`tests/e2e/test_demo.py`) | fake model port only in the integration tests |
| C-4 DemoCommand | integration with fake ports; e2e on a real tiny Llama on CPU (`tests/e2e/test_demo.py`) | fake model port only in the integration tests |
| C-5 PreflightCheck | integration on tmp_path | fake model port only |
| C-6 ExitMapper | unit, no mocks (no property test exists) | none |
| C-7 CommandCatalog | integration through the CLI, no model | none |

## 4. Oracle
Property: the stated invariant holds over generated inputs. Metamorphic: a rerun or a regeneration from stored files gives equal numbers. Intent: the AC's own example. No row of this document uses the property oracle: each row is one example. No differential oracle and no characterization row.

## 5. Targets per tier


## 6. Test data + environments
| Level | Runs where | Data from |
|---|---|---|
| unit | local and CI, no network | factories, seeded |
| integration | local and CI, tmp_path | fake ports (`FakeModels` and `FakeCorpus` in `tests/fakes.py`, which record every model load), seeded |
| e2e | local and CI, CPU | a tiny model built in memory (`TinyLlamaModels` in `tests/fakes.py`, which calls `torch.manual_seed(3)` before building it); no e2e row compares numbers across runs, so thread scheduling cannot flip a result |
| gpu run | an RTX 4090, by hand | pinned public checkpoints; the `gpu` and `slow` markers are declared and no test uses them |

| NFR | Test kind |
|---|---|
| budget of NFR-1 | completion on fake ports: exit 0 and the pass line; the bound is <= 60 s on 4 CPU cores |
| budget of NFR-2 | completion on fake ports: exit 0 and the report files; the bound is <= 5 min on 4 CPU cores |

## 7. Entry / exit / done criteria
Entry: the DS is written. Exit: every RTM row names a test that is green with no skip, xfail or quarantine. Done: every AC and NFR has a row naming a passing test; every failure mode in Sec 2 is named in a row; the repo gate (ruff, basedpyright, import-linter, semgrep, pytest) is green. There is no staging and no canary.

## 8. RTM (one row per AC and NFR)
| AC id | Test id/name | Oracle | Exit criterion |
|-------|--------------|--------|----------------|
| AC-1.1 | integration/test_cli_commands.py::test_run_writes_the_report_under_the_config_name | intent | exit 0, the printed line ends with the report path and results.json under the config name holds the first quant |
| AC-1.2 | integration/test_cli_commands.py::test_run_leaves_no_layer_files_without_the_layers_option | intent | with `--no-layers` the run folder has no layers.md |
| AC-1.3 | integration/test_cli_operations.py::test_run_measures_layers_unless_switched_off | intent | exit 0 and layers.md, layers.png and heatmap.png exist and are non-empty after `run` without `--no-layers` |
| AC-3.1 | e2e/test_smoke.py::test_run_all_writes_each_run_and_an_index | intent | the index links `[one](one/report.md)` and the second run's results hold its config name; the printed index path is asserted in `integration/test_cli_commands.py::test_run_all_writes_each_run_and_an_index` |
| AC-3.2 | e2e/test_smoke.py::test_run_all_skips_a_finished_config_and_reruns_a_changed_one | metamorphic | the second run loads no model for the finished config and loads the reference and the changed quant for the other |
| AC-3.3 | e2e/test_smoke.py::test_run_all_continues_past_a_failure_then_reports_it | intent | SuiteFailed matches '1 of 2 configs failed: bad', the good config still has its results and INDEX.md exists |
| AC-3.4 | e2e/test_smoke.py::test_run_all_refuses_duplicate_names | intent | ValueError matching 'unique' and no run folder or cache is created before the refusal |
| AC-3.5 | unit/test_failure_paths.py::test_load_suite_refuses_a_missing_or_malformed_file | intent | a ConfigError naming the missing file and one naming the malformed file |
| AC-3.6 | integration/test_cli_operations.py::test_suite_refuses_a_gated_config_before_any_run | intent | exit 1, the gated repo is named, and neither config has a run folder |
| AC-3.7 | integration/test_cli_operations.py::test_suite_names_every_failed_config_and_the_count | intent | exit 1 and '2 of 3 configs failed: bad-a, bad-b' in the output; the good config has its report |
| AC-3.8 | integration/test_cli_operations.py::test_suite_aborts_on_an_unexpected_exception_and_indexes_what_finished | intent | KeyError propagates, the earlier config has its report, the later one has no folder and INDEX.md lists the finished one |
| AC-5.1 | integration/test_cli_commands.py::test_smoke_without_a_config_runs_the_self_test | intent | exit 0 and 'smoke: ok' in the output |
| AC-5.2 | unit/test_failure_paths.py::test_selfcheck_refuses_a_quant_with_zero_kl | intent | SmokeFailed matching 'is not above 0'; `e2e/test_demo.py::test_selfcheck_refuses_a_quant_identical_to_the_reference` asserts the real-model case raises ValueError 'never quantized', a different message |
| AC-5.3 | e2e/test_demo.py::test_selfcheck_passes_on_a_real_tiny_llama | intent | the self-check on a real tiny Llama passes and its outputs hold: report.md exists, results.json validates, the reference-against-itself floor is at most 1e-5 nats and every quant's mean KL is above 0 |
| AC-6.1 | integration/test_cli_commands.py::test_smoke_with_a_config_prints_what_it_scored | intent | exit 0 and the output contains 'ok: ' and 'positions, vocab'; the normalised-and-finite check is covered by `unit/test_failure_paths.py::test_smoke_reports_a_clean_reference` and the two refusal tests next to it |
| AC-6.2 | integration/test_cli_commands.py::test_smoke_gpu_also_runs_a_comparison | intent | exit 0 and the output contains 'q-small compared on' |
| AC-6.3 | e2e/test_smoke.py::test_smoke_comparison_refuses_a_quant_identical_to_the_reference | intent | the comparison is refused for a quant identical to the reference; the unit case `unit/test_failure_paths.py::test_smoke_comparison_refuses_a_zero_kl` asserts ConfigError 'identical to the reference' |
| AC-6.4 | e2e/test_smoke.py::test_smoke_refuses_a_gated_quant_before_loading_anything | intent | GatedModel is raised and no model was loaded (`models.loads == []`) |
| AC-7.1 | integration/test_cli_commands.py::test_demo_writes_a_report_with_layer_views | intent | exit 0, report.md, layers.md and the layer images exist, layers.md names rtn-int4 and the local NMSE (dB) column (the swap-KL heading is asserted in unit/shell_extra/test_layer_views_extra.py) |
| AC-7.2 | e2e/test_demo.py::test_demo_quant_is_scored_and_sized_as_packed_int4 | intent | mean KL above 0, floor multiple above 1 and the stored size is None because no checkpoint is written (no size is claimed) |
| AC-8.1 | integration/test_preflight.py::test_command_with_an_unusable_output_dir_exits_1_before_any_model_work; integration/test_cli_operations.py::test_suite_refuses_a_gated_config_before_any_run; integration/test_cli_commands.py::test_smoke_refuses_a_gated_repo_with_exit_1 | intent | the first, parametrized over `run` and `demo`, asserts exit 1 and 'output directory' in the output; the second asserts `suite` exits 1 naming the gated repo with no run folder; the third asserts `smoke` exits 1 with 'is gated' and no output folder |
| AC-8.2 | unit/test_wiring.py::test_prepare_dirs_refuses_an_unwritable_cache | intent | ConfigError matching 'cache directory' |
| AC-8.3 | integration/test_preflight.py::test_path_that_is_a_file_is_refused_naming_the_label | intent | ConfigError whose message names the 'cache directory' role |
| AC-8.4 | integration/test_cli_commands.py::test_smoke_refuses_a_gated_repo_with_exit_1 | intent | exit 1 and 'is gated' in the output |
| AC-8.5 | integration/test_hf_model.py::test_gated_repo_is_refused_before_any_download | intent | GatedModel is raised before any download; the patched `snapshot_download` raises AssertionError if called |
| AC-8.6 | integration/test_preflight.py::test_missing_dir_is_created_and_leaves_no_probe_file | intent | the folder is created and is empty |
| AC-9.1 | integration/test_cli_operations.py::test_dry_run_prints_the_pinned_plan_and_loads_nothing | intent | exit 0, the reference and quant lines carry their pinned revision, the model context is never built and the output folder is not created |
| AC-9.2 | unit/test_teacher_runner.py::test_preflight_refuses_when_storage_is_too_small | intent | HostStorageInsufficient matching 'needs' |
| AC-10.1 | integration/test_cli_commands.py::test_run_reports_a_pipeline_error_as_one_line_and_exit_1 | intent | exit 1, 'error: org/locked needs a licence' present, no 'Traceback' and no model loaded |
| AC-10.2 | unit/test_cli.py::test_bad_config_is_one_message_and_exit_1 | intent | exit 1 and the output names bad.toml |
| AC-10.3 | integration/test_cli_commands.py::test_a_missing_config_file_is_a_usage_error | intent | exit code 2 for a missing config file |
| AC-10.4 | unit/test_failure_paths.py::test_load_config_names_the_file_for_a_missing_path | intent | ConfigError matching 'absent.toml' |
| AC-10.5 | integration/test_cli_operations.py::test_an_undefined_option_is_a_usage_error_with_status_2 | intent | exit 2 and 'Usage:' in the output |
| AC-10.6 | unit/shell_extra/test_cli_usage.py::test_a_full_disk_is_one_error_line_naming_the_file | intent | exit 1 and one 'no space left on device' line naming the file; a PermissionError keeps its traceback |
| AC-11.1 | unit/test_cli.py::test_shipped_config_validates | intent | the shipped config validates, its name equals its file stem and it includes the wikitext2 corpus |
| AC-11.2 | unit/test_cli.py::test_suite_lists_only_shipped_configs | intent | the suite is exactly qwen3.5-4b and gemma-4-e4b |
| AC-12.1 | unit/test_cli.py::test_list_prints_config_names | intent | exit 0 and 'demo-cpu.toml' in the output |
| AC-13.1 | integration/test_cli_operations.py::test_no_arguments_prints_the_list_of_commands | intent | every command name appears in the output |
| AC-13.2 | integration/test_cli_operations.py::test_every_command_help_carries_an_example_that_names_it, integration/test_cli_operations.py::test_the_list_example_runs_and_exits_0 | intent | each help text has an `Example:` line naming its command; the list example exits 0 |
| NFR-1 | integration/test_cli_commands.py::test_smoke_without_a_config_runs_the_self_test | intent | exit 0 and 'smoke: ok' on fake ports |
| NFR-2 | integration/test_cli_commands.py::test_demo_writes_a_report_with_layer_views | intent | exit 0 and the report files on fake ports |

## Known gaps

- The commands are exercised on fake ports. A real download, a real card shortfall and a real out-of-memory exit are covered only by the by-hand GPU runs and the `gpu`-marked tests that CI deselects.
- No test runs the room check against a full disk; it is tested through injected sizes (`unit/test_resources.py`, ADR-0011).
