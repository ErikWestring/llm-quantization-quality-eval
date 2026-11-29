---
id: TS-004
status: Approved
owner: maintainers
verifies: PRD-004
---
# Test strategy: Reporting and reproducibility (TS-004)

## 1. Scope
In: every acceptance criterion and NFR of the parent PRD, through the public entry points and the stored files. Not: the model libraries, the dataset libraries and the plotting library. Mocks only at the model port and the corpus port; everything else is real (no clock seam exists in `src/` or `tests/`).

## 2. Risk analysis
| Failure mode | Tier | Why it matters |
|---|---|---|
| write interrupted | 3 | the file that was at the target path is kept and no partial file remains; red under AC-7.2 |
| unreadable file or unsupported schema version | 3 | schema error naming the file; red under AC-6.1 |
| required output missing or empty after the run | 3 | the run fails naming the missing report.md and results.json (the AC-1.2 test); red under AC-1.2 |
| regeneration from a missing, foreign or incomplete per-window file | 3 | exit 1 with a message naming the cause; red under AC-5.1 to AC-5.4 |
| results disagree with their configuration (missing corpus, quants out of order) | 3 | the results are refused; red under AC-6.3 |
| a failed run leaves no failure note, or a good run keeps an old one | 3 | FAILED.md written on failure and cleared on success; red under AC-10.1 and AC-10.2; the no-note-on-Ctrl-C case is AC-10.3 |

## 3. Levels + responsibilities
| Component (DS) | Level | Mocks |
|---|---|---|
| C-1 OutputCheck | integration on tmp_path | fake model port only |
| C-2 ReportRenderer | integration, no mocks (no unit test of its own and no property test exist; `unit/test_wiring.py` reaches it only through `run_and_write`) | none |
| C-3 Regenerator | integration on tmp_path | none (it has no model port) |
| C-4 RecordReader | integration on tmp_path | fake model port only |
| C-5 AtomicWriter | integration on tmp_path | fake model port only |
| C-6 RunLogger | integration on tmp_path | fake model port only |
| C-7 FailureNote | integration on tmp_path | fake model port only |
| C-8 RunIndex | integration on tmp_path | fake model port only |

## 4. Oracle
Property: the stated invariant holds over generated inputs. Metamorphic: a rerun or a regeneration from stored files gives equal numbers. Intent: the AC's own example. No row needs a differential or characterization oracle: the outputs carry paths and timestamps, so a golden file would need normalisation that nothing here provides.

## 5. Targets per tier
Tier 4 target: each RTM row names the positive or negative case it asserts, and each requirement has at least one case that fails when the behaviour is wrong. Unit tests need no network or GPU; integration tests use fake ports; the end-to-end tests run a tiny in-memory Llama on a CPU.

## 6. Test data + environments
| Level | Runs where | Data from |
|---|---|---|
| unit | local and CI, no network | factories, seeded |
| integration | local and CI, tmp_path | fake ports, seeded |
| e2e | local and CI, CPU | a tiny model built in memory; no PRD-004 criterion runs at this level (the e2e tests belong to TS-001 and TS-005) |

A GPU run is done by hand on an RTX 4090 with pinned public checkpoints. It is not a test level: the `gpu` and `slow` markers are declared in `pyproject.toml`, no test uses them, and the gate runs `pytest -m "not gpu and not slow"`.

| NFR | Test kind |
|---|---|
| budget of NFR-1 | a timing assertion of <= 30 s on a two-quant, two-corpus regeneration with fake ports |

## 7. Entry / exit / done criteria
Entry: DS-004 is written. Exit: every RTM row names a test that is green in one `nice -n 19 make check` run with no skip, xfail or quarantine. Done: every AC and NFR has a row naming a passing test; every failure mode in Sec 2 is named in a row; the repo gate (ruff, basedpyright, import-linter, semgrep, pytest) is green. Not in scope: staging and canary (the repo has none).

## 8. RTM (one row per AC and NFR)
| AC id | Test id/name | Oracle | Exit criterion |
|-------|--------------|--------|----------------|
| AC-1.1 | integration/test_cli_commands.py::test_demo_writes_a_report_with_layer_views; integration/test_report.py::test_write_produces_every_file_and_round_trips | intent | the first asserts report.md, layers.md and the layer images exist after the demo command; the second asserts the report, results.json, the images and layers.md are written and non-empty |
| AC-1.2 | integration/test_preflight.py::test_verify_written_names_missing_and_empty_files | intent | OutputMissing is raised naming every file of the required set that is missing or empty: report.md (empty) and results.json (absent) |
| AC-1.3 | unit/test_per_window_store.py::test_round_trip_keeps_every_arm_corpus_block_and_value | intent | the stored keys equal the written (arm, corpus) pairs; window order is in `unit/test_per_window_store.py::test_window_order_is_preserved` |
| AC-2.1 | integration/test_report.py::test_results_must_follow_config_quant_order; integration/test_report.py::test_write_produces_every_file_and_round_trips | intent | the first is the PRD `verified_by` test and shows results out of config order are rejected; the second shows the fixture's q4 row precedes its q8 row in the report |
| AC-2.2 | integration/test_report.py::test_write_produces_every_file_and_round_trips | intent | the report contains 'tuned for different goals' |
| AC-2.3 | integration/test_report.py::test_interval_must_be_ordered | intent | an interval with its estimate outside its bounds raises ValueError 'not ordered' |
| AC-3.1 | integration/test_prd004_gaps.py::test_report_states_reference_revision_noise_floor_per_corpus_and_environment | intent | the rendered report holds the reference line with its repository and revision, one noise-floor line per corpus (wikitext2 and c4) and the environment line |
| AC-3.2 | integration/test_prd004_gaps.py::test_caveat_appears_under_the_caveats_heading | intent | the caveat is the first entry under the '## Caveats' heading; a report with no caveats has no such heading |
| AC-3.3 | integration/test_prd004_gaps.py::test_report_sections_run_from_disclaimer_through_corpus_tables_to_environment | intent | the headings are the run name, one per corpus and the environment, in that order, the disclaimer sits before the first corpus and each corpus links its mean-KL image |
| AC-3.4 | integration/test_report.py::test_write_produces_every_file_and_round_trips | intent | the report holds one table per corpus with a row per quant, in config order |
| AC-4.1 | unit/test_cli.py::test_report_regenerates_a_run_directory_in_place | metamorphic | `qeval report` on a run directory exits 0, writes a non-empty report.md and leaves results.json equal to the stored one |
| AC-4.2 | integration/test_prd004_gaps.py::test_regeneration_loads_no_model_and_opens_no_connection | intent | with the model loader, the download call and socket connection all raising, regeneration succeeds and the report text equals the original |
| AC-5.1 | unit/test_cli.py::test_report_refuses_a_run_without_per_window_parquet | intent | exit 1 and a message naming per_window.parquet |
| AC-5.2 | unit/test_cli.py::test_report_refuses_a_parquet_from_another_run | intent | exit 1 and the message contains 'mean KL' |
| AC-5.3 | unit/test_cli.py::test_report_refuses_a_parquet_missing_a_quant | intent | exit 1 and the message contains 'no rows for q-small' |
| AC-5.4 | unit/test_per_window_store.py::test_a_corrupt_file_is_refused | intent | a corrupt file raises SchemaMismatch; a missing file is a SchemaMismatch naming it (`unit/test_per_window_store.py::test_a_missing_file_is_a_schema_mismatch_naming_it`) and a file with other columns is refused (`unit/test_per_window_store.py::test_a_file_with_other_columns_is_refused`) |
| AC-6.1 | integration/test_report.py::test_corrupt_results_file_raises_schema_mismatch | intent | SchemaMismatch is raised and its message matches 'results.json' |
| AC-6.2 | unit/test_failure_paths.py::test_results_refuse_another_schema_version | intent | ValueError matching 'schema_version 0' |
| AC-6.3 | unit/test_failure_paths.py::test_results_refuse_scores_missing_a_corpus | intent | scores missing a corpus are refused; quants out of config order are covered by `unit/test_failure_paths.py::test_results_refuse_quants_that_do_not_follow_the_config` |
| AC-7.1 | unit/test_atomic_write.py::test_write_creates_the_file_with_the_bytes_and_leaves_no_temp | intent | the file holds the bytes written and no temporary file remains; the negative case is AC-7.2 (failed rename) |
| AC-7.2 | unit/test_atomic_write.py::test_failed_rename_keeps_the_old_file_and_removes_the_temp | intent | on a failed rename the old bytes are unchanged and only the target file is left |
| AC-7.3 | unit/test_per_window_store.py::test_write_leaves_no_partial_file | intent | after a successful per-window write only the target file exists |
| AC-8.1 | integration/test_cli_commands.py::test_log_file_option_records_the_run; unit/test_failure_paths.py::test_log_file_gets_the_records_and_its_directory_is_created | intent | the first asserts the log file written by the CLI option holds 'reference scored'; the second asserts a log file under a nested `deep` directory is created and holds the records |
| AC-8.2 | unit/test_failure_paths.py::test_unknown_log_level_is_refused | intent | ValueError matching "unknown log level 'LOUD'" |
| AC-9.1 | integration/test_prd004_gaps.py::test_run_folder_log_holds_timestamped_records_of_the_run; integration/test_prd004_gaps.py::test_run_folder_log_names_the_resolved_revision_of_a_loaded_model | intent | run.jsonl holds records with exactly the keys time, level, logger and message, including the reference and quant scoring events; a model load through the real loader logs its repository and resolved revision |
| AC-10.1 | unit/test_wiring.py::test_a_failed_run_leaves_failed_md_and_still_raises | intent | FAILED.md holds the error message and a traceback and the RuntimeError reaches the caller |
| AC-10.2 | unit/test_wiring.py::test_a_good_run_clears_an_old_failed_md | intent | after a good run an old FAILED.md is gone |
| AC-10.3 | integration/test_prd004_gaps.py::test_an_interrupted_run_leaves_no_failed_note | intent | a KeyboardInterrupt and a SystemExit from the run both propagate and leave no FAILED.md |
| AC-11.1 | integration/test_report.py::test_index_lists_runs | intent | the index links `[a](a/report.md)` |
| AC-11.2 | integration/test_prd004_gaps.py::test_index_lists_run_folders_in_alphabetical_order_of_name | intent | folders b-run (created first) and a-run (created second) are listed a-run, then b-run |
| AC-12.1 | unit/test_bootstrap_ci.py::test_unweighted_is_plain_mean_and_seed_is_deterministic | metamorphic | the same input and seed give an equal bootstrap interval twice |
| AC-13.1 | integration/test_prd004_gaps.py::test_mean_kl_recomputed_from_the_per_window_file_matches_the_stored_value | metamorphic | for each of two quants on the corpus, the mean of the stored per-window KL equals the stored mean KL within a relative 1e-6 |
| NFR-1 | integration/test_prd004_gaps.py::test_regeneration_of_a_two_quant_two_corpus_run_fits_the_time_budget | intent | regeneration of a two-quant, two-corpus run takes at most 30 s wall time |

## Known gaps

- NFR-1 asserts a 30 s wall-clock budget, so it depends on the machine; a heavily loaded host can fail it without a code change. A failure on a loaded host is rerun on an idle one, never skipped or marked xfail. No measured baseline is recorded here, so the 30 s budget catches only a gross regression, not a gradual one.
- The reports are asserted on stored fixtures and a tiny-model run; the plots of published GPU runs are not compared pixel by pixel.
