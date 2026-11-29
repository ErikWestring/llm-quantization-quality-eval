---
id: TS-001
status: Approved
owner: maintainers
verifies: PRD-001
---
# Test strategy: Quality evaluation of quantized LLMs (umbrella) (TS-001)
This file (`docs/tests/TS-001-qeval.md`) is the TS-001; there is no other TS-001 file.

## 1. Scope
In: every acceptance criterion and NFR of the parent PRD (PRD-001 carries 15 ACs and NFR-1 in its spec; the AC ids in Sec 8 are PRD-001's own), through the public entry points (`qeval run`, `run-all`, `report`, `smoke`, `demo`) and the stored files. Not: the model libraries, the dataset libraries and the plotting library. Mocks only at the model port and the corpus port; no test mocks the clock; everything else is real.

## 2. Risk analysis
| Failure mode | Tier | Why it matters |
|---|---|---|
| invalid config, gated or missing checkpoint, unwritable output | 4 | one-line error, non-zero exit, no report; red under AC-1.2 |
| an out-of-memory or NaN score mid-run | 4 | failure note written, error re-raised, earlier files kept; NaN is PRD-002 AC-11.1 (RTM in TS-002); an out-of-memory error takes the same failure-note path as any failing run (AC-5.3) |
| checkpoint dtype differs from the protocol dtype | 4 | guarded by the teacher-cache identity, which includes the dtype, and by the suite refusal of mixed dtypes; no PRD AC names it, so it has no RTM row |
| file of another schema version | 4 | rejected with a SchemaMismatch error; PRD-004 AC-6.1 (RTM in TS-004) |

## 3. Levels + responsibilities
| Component (DS) | Level | Mocks |
|---|---|---|
| C-1 RunConfigGate | integration on tmp_path | fake model port only |
| C-2 ModelRunner | unit and property, no mocks | none |
| C-3 TeacherCache | integration on tmp_path | fake model port only |
| C-4 DivergenceScorer | unit and property, no mocks | none |
| C-6 ResultStore | integration on tmp_path | fake model port only |
| C-7 SelfTest | e2e on a tiny model, CPU | the model port is backed by a real tiny Llama built in memory (`TinyLlamaModels`); the corpus port is a fake; nothing else is mocked |

## 4. Oracle
Property: the stated invariant holds over generated inputs. Metamorphic: a rerun or a regeneration from stored files gives equal numbers. Intent: the AC's own example. No differential oracle (there is no second implementation to compare against; the comparator rests on property tests) and no characterization row (no legacy behaviour to pin).

## 5. Targets per tier
Tier 4 target: each RTM row names the positive or negative case it asserts, and each requirement has at least one case that fails when the behaviour is wrong. Unit tests need no network or GPU; integration tests use fake ports; the end-to-end tests run a tiny in-memory Llama on a CPU.

## 6. Test data + environments
| Level | Runs where | Data from |
|---|---|---|
| unit | local and CI, no network | factories, seeded |
| integration | local and CI, tmp_path | fake ports, seeded |
| e2e | local and CI, CPU | a tiny model built in memory |
| gpu run | an RTX 4090, by hand | pinned public checkpoints; the `gpu` and `slow` markers are used only by GPU-gated tests (`tests/e2e/test_real_checkpoint.py`, `tests/unit/test_gpu_check.py`, `tests/unit/test_gpu_memory.py`) that CI deselects |

| NFR | Test kind |
|---|---|
| budget of NFR-1 | completion: the self-test runs to the end and prints its pass line; the PRD's 10 min on 4 CPU cores bound is the reference environment of that run |

## 7. Entry / exit / done criteria
Entry: the DS is written. Exit: every RTM row names a test that is green under `nice -n 19 make check` with no skip, xfail or quarantine (the Makefile deselects `gpu` and `slow` by marker, and no test carries either). Done: every AC and NFR of PRD-001 has a row naming a passing test; every failure mode in Sec 2 that has an AC is named in a row; the repo gate (ruff, basedpyright, import-linter, semgrep, pytest) is green. There is no staging and no canary.

## 8. RTM (one row per AC and NFR of PRD-001; the last row is a cross-reference to TS-002 and is not counted)

| AC id | Test id/name | Oracle | Exit criterion |
|-------|--------------|--------|----------------|
| AC-1.1 | integration/test_cli_commands.py::test_run_writes_the_report_under_the_config_name; unit/test_run_eval.py::test_more_noise_means_more_kl_and_results_validate | intent | the first asserts the report is written under the config name and carries the first quant's name; the second asserts mean KL and top-1 agreement estimates move with noise and the stored results validate |
| AC-1.2 | unit/test_failure_paths.py::test_a_run_needs_a_quant | intent | config validation raises ValueError 'at least one quant'; the test asserts only the ValueError message (that no model is loaded is not asserted) |
| AC-2.1 | integration/test_report.py::test_rows_say_whether_they_are_within_the_noise_floor; integration/test_report.py::test_a_row_inside_the_floor_is_labelled_within_noise | intent | a row whose interval starts above the floor's upper bound is labelled 'above noise', one that starts at or below it 'within noise' |
| AC-2.3 | integration/test_report.py::test_the_headline_column_is_mean_kl_before_any_other_score | intent | each quant has its own row with its numbers against the reference, and the headline column is mean KL before any other score |
| AC-2.2 | integration/test_report.py::test_rows_say_whether_they_are_within_the_noise_floor; integration/test_report.py::test_floor_multiple_above_the_cap_is_shown_as_a_bound | intent | the report has a 'vs floor' column and labels rows 'above noise' or 'within noise'; the second test covers the lower bound `>10,000x`, which is PRD-001 AC-2.2's own cap (`_FLOOR_MULTIPLE_CAP` in `adapters/report.py`) |
| AC-3.1 | unit/test_prd001_gaps.py::test_stored_run_pins_every_input_and_names_software_and_gpu | intent | a stored run read back has a 40-hex revision on the reference, every quant and every corpus, and an environment record with python, torch and transformers versions and the GPU model (device name patched in); git sha and dirty flag are in `integration/test_env.py::test_clean_then_dirty_checkout`; config-side pinning is in `integration/test_corpus.py::test_every_corpus_is_pinned_to_a_full_sha` |
| AC-3.2 | unit/test_cli.py::test_report_regenerates_a_run_directory_in_place | metamorphic | `qeval report` on a run directory exits 0, writes a non-empty report.md and leaves results.json equal to the stored one; report.md is non-empty and results.json equals the stored one |
| AC-3.3 | unit/test_prd001_gaps.py::test_repeating_a_run_reproduces_every_mean_divergence | metamorphic | two runs with separate caches on the deterministic fake ports give mean KL equal within 1e-7 nats for every quant |
| AC-4.1 | unit/test_prd001_gaps.py::test_report_states_context_stride_tokens_and_precision | intent | the rendered report has a protocol line with the context length, stride, token count and precision of the run's config |
| AC-5.1 | integration/test_report.py::test_write_produces_every_file_and_round_trips; unit/test_prd001_gaps.py::test_every_checkpoint_has_a_row_in_the_same_table | intent | the report table lists q4 and q8 in config order and the results round-trip; a run with two quants renders one row per quant in one table, each holding its mean KL |
| AC-5.2 | integration/test_report.py::test_a_row_inside_the_floor_is_labelled_within_noise; unit/test_prd001_gaps.py::test_a_checkpoint_within_the_noise_floor_keeps_its_row_and_numbers | intent | a checkpoint whose loss is within the noise floor keeps its row with its mean KL, labelled 'within noise', while the checkpoint above the floor is labelled 'above noise' |
| AC-5.3 | unit/test_wiring.py::test_a_failed_run_leaves_failed_md_and_still_raises | intent | a failing run leaves FAILED.md and re-raises the error to the caller (PRD-001 `verified_by` names this test) |
| AC-6.1 | integration/test_cli_commands.py::test_smoke_without_a_config_runs_the_self_test | intent | with fake ports, exit 0 and 'smoke: ok' in the output; the real tiny-model run is `e2e/test_demo.py::test_selfcheck_passes_on_a_real_tiny_llama` |
| AC-6.3 | e2e/test_demo.py::test_selfcheck_refuses_a_quant_identical_to_the_reference; integration/test_cli_commands.py::test_a_failed_selfcheck_prints_one_error_line_and_exits_1 | intent | the self-check refuses a quant identical to the reference; a self-check that raises SmokeFailed makes the command exit 1 with one `error:` line and no `smoke: ok` |
| AC-6.2 | integration/test_cli_commands.py::test_demo_writes_a_report_with_layer_views | intent | exit 0, report.md and layers.md exist, and layers.md names the quant and has the local NMSE (dB) column |
| NFR-1 | integration/test_cli_commands.py::test_smoke_without_a_config_runs_the_self_test | intent | the self-test completes on CPU: exit 0 and 'smoke: ok' |
| (cross-reference, owned by TS-002) PRD-002 AC-11.1 (failure mode, Sec 2) | unit/test_run_eval.py::test_nan_quant_outputs_are_refused_with_the_windows_named | intent | a NaN per-window score raises ValueError naming the windows; the failure note is in `unit/test_wiring.py::test_a_failed_run_leaves_failed_md_and_still_raises`. Row owned by TS-002 |

## Known gaps

- The CPU self-test and demo run on a tiny model on fake ports. Real GPU numbers (Qwen3.5-4B, Gemma 4 E4B under `results/`) come from by-hand runs; `e2e/test_real_checkpoint.py` is `gpu` and `slow` marked and CI deselects it, so no automated test reproduces a published row.
