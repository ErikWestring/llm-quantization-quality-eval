---
id: TS-002
status: Approved
owner: maintainers
verifies: PRD-002
---
# Test strategy: Measurement of quality loss (TS-002)

## 1. Scope
In: every acceptance criterion and NFR of the parent PRD, through the public entry points, the stored files and the internal functions named in the RTM (`times_floor`, the quantile function, the interval function). Not: the model libraries, the dataset libraries, the plotting library, and staging or canary environments (the repo has none). No PRD-002 criterion is verified at e2e level: the e2e tests in `tests/e2e` belong to TS-001 and TS-005. Mocks only at the model port and the corpus port; everything else is real (no clock seam exists in `src/` or `tests/`).

## 2. Risk analysis
| Failure mode | Tier | Why it matters |
|---|---|---|
| quant identical to the reference (per-window scores equal, a clone never quantized) | 4 | refused with an error; red under AC-1.1 |
| corpus yields no usable windows | 4 | error naming the corpus; red under AC-1.3. |
| revision is not a full 40-character identifier | 4 | refused naming the revision; red under AC-7.1 |
| stored identity differs from the requested one | 4 | a different cache key, so the stored entry is not used; AC-8.1 |
| a window's divergence is NaN | 4 | run fails with an error naming the metric and windows; AC-11.1. |
| a divergence is computed wrongly (tail bucket, top-k, floor) with no error raised | 4 | a silently wrong headline number; guarded by `unit/test_divergence.py::test_kl_matches_the_closed_form_without_a_tail`, `test_kl_counts_the_tail_bucket` and `property/test_kl_properties.py`; these guard the divergence meter (C-2) as a whole, not one AC, so the RTM (one row per AC and NFR) does not list them |
| an interval bound is wrong, no error raised | 4 | a silently wrong within/above-noise label; guarded by AC-2.1, AC-2.2 and AC-4.3 tests |

## 3. Levels + responsibilities
| Component (DS) | Level | Mocks |
|---|---|---|
| C-1 ScoringInputGate | integration on tmp_path | fake model port only |
| C-2 DivergenceMeter | unit and property, no mocks | none |
| C-3 IntervalEstimator | unit and property, no mocks | none |
| C-4 NoiseFloorMeter | unit and property, no mocks | none |
| C-6 ReferenceReuse | integration on tmp_path | fake model port only |

## 4. Oracle
Property: the stated invariant holds over generated inputs. Metamorphic: a rerun or a regeneration from stored files gives equal numbers. Intent: the AC's own example. Differential: agreement with a reference implementation (AC-12.1 against `torch.quantile`). No characterization row.

## 5. Targets per tier
Tier 4 target: each RTM row has a positive and a negative case; each RTM row names the positive or negative case it asserts. Every Protocol seam has one contract test per implementation; boundary values are parametrized. Coverage gate: line coverage, `--cov-fail-under=98` in the Makefile (`test` target); there is no branch gate.

## 6. Test data + environments
| Level | Runs where | Data from |
|---|---|---|
| unit | local and CI, no network | factories, seeded |
| integration | local and CI, tmp_path | fake ports, seeded |
| e2e | local and CI, CPU | a tiny model built in memory |
The GPU path is run by hand on an RTX 4090 with pinned public checkpoints, outside the gates; the `gpu` and `slow` markers are declared and no test uses them.

| NFR | Test kind |
|---|---|
| NFR-1 | a test that bootstraps twice with different seeds at 10,000 resamples and compares interval widths (relative difference <= 5 %) |

## 7. Entry / exit / done criteria
Entry: the DS is written. Exit: every RTM row names a test that is green with no skip, xfail or quarantine. Done: every AC and NFR has a row naming a passing test; every failure mode in Sec 2 is named in a Sec 2 row, and in an RTM row where it maps to an AC (the two silent-wrong-number modes guard the meters and are listed with their tests in Sec 2); the repo gate (ruff, basedpyright, import-linter, semgrep, pytest) is green.

## 8. RTM (one row per AC and NFR)
| AC id | Test id/name | Oracle | Exit criterion |
|-------|--------------|--------|----------------|
| AC-1.1 | unit/test_run_eval.py::test_unquantized_clone_is_refused | intent | a clone that was never quantized raises ValueError 'never quantized' instead of producing a score |
| AC-1.2 | unit/test_run_eval.py::test_more_noise_means_more_kl_and_results_validate | intent | mean KL is above 0 and rises with noise, top-1 agreement falls with noise, results validate |
| AC-1.3 | unit/test_failure_paths.py::test_too_few_windows_for_the_bootstrap_is_refused | intent | config validation raises ValueError 'windows per corpus' on too short a protocol; the test asserts only the ValueError message (that no model is loaded is not asserted). Corpus-side refusal: `integration/test_corpus.py::test_too_short_corpus_raises` |
| AC-2.1 | unit/test_prd002_gaps.py::test_interval_with_spread_brackets_its_mean_strictly; unit/test_load_bearing_batch_a.py::test_bootstrap_ci_is_ordered_and_centred_on_the_sample_mean | property | for values with a non-zero spread lower < mean < upper holds strictly; the second test checks the order low <= high and that the mean equals the sample mean |
| AC-2.2 | unit/test_bootstrap_ci.py::test_constant_values_give_point_interval | intent | constant input gives a point interval |
| AC-3.1 | unit/test_run_eval.py::test_noise_floor_rescores_the_reference_at_a_second_batch_size | intent | the reference is rescored at a second batch size and a caveat names both sizes; `unit/test_run_eval.py::test_more_noise_means_more_kl_and_results_validate` asserts a floor in [0, resolution) and a floor multiple on each quant (resolution is `FLOOR_RESOLUTION_NATS` = 1e-7 nats in `app/run_eval.py`, the float32 cache resolution) |
| AC-3.2 | unit/test_prd002_gaps.py::test_a_zero_floor_is_divided_at_the_resolution_and_stored_as_measured; unit/test_stats.py::test_times_floor_and_delta_ppl | intent | a reference scoring identically at both batch sizes gives a stored floor below 1e-7, a finite floor multiple equal to mean KL / 1e-7, and the stored floor is the measured value; `times_floor` itself raises ValueError on a non-positive floor, the clamp is in `app/run_eval.py` |
| AC-4.1 | integration/test_report.py::test_rows_say_whether_they_are_within_the_noise_floor (shared with AC-4.2); integration/test_report.py::test_a_row_inside_the_floor_is_labelled_within_noise | intent | the first asserts the 'vs floor' column, 'above noise' twice and no 'within noise' when both rows are above the floor; the second labels a row of mean KL 0.0005 'within noise' |
| AC-4.2 | integration/test_report.py::test_rows_say_whether_they_are_within_the_noise_floor | intent | the test asserts 'above noise' twice and no 'within noise' when both rows are above the floor. |
| AC-4.3 | integration/test_report.py::test_a_row_inside_the_floor_is_labelled_within_noise | intent | a row with mean KL 0.0005 against the floor is labelled 'within noise' once |
| AC-5.1 | unit/test_prd002_gaps.py::test_three_quants_hold_independent_scores_against_the_reference | intent | three quants give one score per quant on the corpus; the quant result has no field naming another quant; a quant's score is equal whether it is scored with two others or alone |
| AC-6.1 | unit/test_bootstrap_ci.py::test_unweighted_is_plain_mean_and_seed_is_deterministic | metamorphic | one seed gives the same bootstrap interval twice |
| AC-7.1 | unit/test_schema.py::test_unpinned_revision_is_refused | intent | an unpinned revision is refused at config validation, before any model is touched; length is also covered by `unit/test_load_bearing_batch_a.py::test_a_revision_that_is_not_40_chars_is_refused` |
| AC-8.1 | unit/test_teacher_cache.py::test_different_token_ids_get_a_different_key | intent | changed token ids give a different cache key; `unit/test_run_eval.py::test_dtype_is_part_of_the_teacher_identity` shows a changed dtype gives a different key, `unit/test_teacher_cache.py::test_rebuild_reuses_shard_and_mismatch_raises` shows a mismatching shard raises CacheMismatch, and `unit/test_teacher_cache.py::test_load_shard_refuses_a_cache_built_on_other_gdn_kernels` shows a shard recorded on other GDN kernels is refused |
| AC-8.2 | unit/test_teacher_cache.py::test_rebuild_reuses_shard_and_mismatch_raises; unit/test_run_eval.py::test_second_run_reuses_the_teacher_cache; unit/test_run_eval.py::test_reference_traces_stay_on_disk_after_runs | metamorphic | a second run gives equal scores, and the shard files keep their modification time (not rebuilt) at cache level and across a run |
| AC-8.3 | unit/test_teacher_cache.py::test_rebuild_reuses_shard_and_mismatch_raises | intent | a shard copied in under the wrong key raises CacheMismatch |
| AC-9.1 | unit/test_prd002_gaps.py::test_null_and_inconclusive_pairs_keep_their_difference_and_interval; unit/test_prd002_gaps.py::test_a_barely_noisy_quant_is_stored_with_its_numbers; unit/test_run_eval.py::test_more_noise_means_more_kl_and_results_validate | intent | the paired difference of a zero-ish, a negative and an interval-spanning pair returns the mean with an ordered interval; a quant with almost no noise is stored and read back with mean KL, delta perplexity and their intervals |
| AC-10.1 | unit/test_prd002_gaps.py::test_calibration_set_equal_to_a_scored_corpus_is_listed_as_overlap | intent | a quant whose calibration set name equals the scored corpus lists it in `calibration_overlap` and the run completes; a quant with another calibration set lists nothing |
| AC-11.1 | unit/test_run_eval.py::test_nan_quant_outputs_are_refused_with_the_windows_named | intent | a NaN per-window score raises ValueError 'non-finite per-window' naming the windows |
| AC-12.1 | unit/test_prd002_gaps.py::test_stored_score_holds_median_p99_p999_and_max_in_order; unit/test_stats.py::test_quantiles_match_torch_quantile | differential | the stored corpus score read back has median, p99, p99.9 and max with 0 < median <= p99 <= p99.9 <= max; the quantile function matches torch.quantile |
| NFR-1 | unit/test_prd002_gaps.py::test_interval_width_is_stable_across_resampling_seeds | property | three seed pairs on the same 120 values at the default 10,000 resamples give interval widths within 5 % of their mean; the whole threshold is measured |

## Known gaps

- No test flips tensor bytes in a teacher shard against its `tensors_sha256` checksum; the only checksum test covers the older shard without one (`integration/extra/test_cache_behaviour.py`, see ADR-0007).
- The real-checkpoint path (`e2e/test_real_checkpoint.py`) is `gpu` and `slow` marked, so CI deselects it; GPU numbers come from by-hand runs under `results/`.
- ADR-0006: the chunked head is compared with the whole-window KL only on a tiny model pair, not at full vocabulary scale.
