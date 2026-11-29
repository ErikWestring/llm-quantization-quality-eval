---
id: TS-003
status: Approved
owner: maintainers
verifies: PRD-003
---
# Test strategy: Layer analysis of a quantized model (TS-003)

## 1. Scope
In: every acceptance criterion and NFR of the parent PRD, through the public entry points, the stored files and the internal functions named in the RTM. Not: the model libraries, the dataset libraries, the plotting library, and staging or canary environments (the repo has none). No test named here mocks the corpus port or the clock: the block-error and swap tests use small in-memory models, and the report tests build a `Results` object by hand and call `FileReport.write`. No PRD-003 criterion is verified at e2e level; the e2e tests in `tests/e2e` belong to TS-001 and TS-005.

## 2. Risk analysis
| Failure mode | Tier | Why it matters |
|---|---|---|
| layer layout differs from the reference | 3 | the swap meter refuses a quant with another layer layout (unit level, AC-7.1); the report then shows the 'Layer-swap KL: not measured' line (`integration/test_report.py::test_layers_report_says_when_swap_kl_was_not_measured`) |
| not enough GPU memory for the swap pass | 3 | a failure in the layer pass leaves the headline files on disk and records the failure in layers.md (`integration/test_prd003_gaps.py::test_a_layer_count_mismatch_leaves_the_headline_report_and_says_so_in_layers_md`) |
| layer views alter a headline value | 3 | the headline files are written before the layer pass (DS-003 Sec 3); the same test shows report.md and results.json survive a failing layer pass |

## 3. Levels + responsibilities
| Component (DS) | Level | Mocks |
|---|---|---|
| C-2 BlockErrorMeter | unit and property, no mocks | none |
| C-3 LayerSwapMeter | unit and property, no mocks | none |
| C-5 HeatmapWriter | integration on tmp_path | none: `Results` built by hand |

DS-003 has no C-1 or C-4 component. The layout gate (PRD-003 AC-4.1) and the ordered layer table (AC-5.1) are covered at integration level on a tiny Llama.

## 4. Oracle
Property: the stated invariant holds over generated inputs. Metamorphic: a rerun or a regeneration from stored files gives equal numbers; no row here uses it. Intent: the AC's own example. No differential oracle and no characterization row.

## 5. Targets per tier
Tier 3: each RTM row has at least one case; a negative case is required where the AC's then-clause includes a refusal or a zero result, and the nonzero/zero pairs of AC-1.1/1.2 and AC-3.1/3.2 provide the zero-result negatives; AC-7.1's refusal is exercised at unit level, where the swap meter raises. Every Protocol seam has one contract test per implementation; boundary values are parametrized. Coverage gate: line coverage, `--cov-fail-under=98` in the Makefile (`test` target). C-2 and C-3 are numeric but stay Tier 3 because their results are diagnostic views, not the headline scores, which are Tier 4 in TS-002 (Sec 2 there); the headline files are written before the layer pass.

## 6. Test data + environments
| Level | Runs where | Data from |
|---|---|---|
| unit | local and CI, no network | factories, seeded |
| integration | local and CI, tmp_path | fake ports, seeded |
| e2e | local and CI, CPU | a tiny model built in memory |
| gpu run | an RTX 4090, by hand | pinned public checkpoints; the `gpu` and `slow` markers are declared in `pyproject.toml` and no test uses them |

| NFR | Test kind |
|---|---|
| budget of NFR-1 | the probe size is asserted: layer analysis reads 4 probe windows of a 40-window corpus |

## 7. Entry / exit / done criteria
Entry: the DS is written. Exit: every RTM row names a test that is green with no skip, xfail or quarantine. Done: every AC and NFR has a row naming a passing test; the repo gate (ruff, basedpyright, import-linter, semgrep, pytest) is green.

## 8. RTM (one row per AC and NFR)
| AC id | Test id/name | Oracle | Exit criterion |
|-------|--------------|--------|----------------|
| AC-1.1 | unit/test_layer_diff.py::test_local_error_stays_in_the_changed_block_and_propagates_downstream | intent | each module of a two-layer model (four modules: self_attn and mlp in each layer) has a local and a propagated error; the changed block has local error above 0 and the downstream block has propagated error above 0 |
| AC-1.2 | unit/test_layer_diff.py::test_identity_build_has_zero_error_everywhere | intent | an identity build gives local and propagated error 0 on all four modules of the same two-layer model; paired with the nonzero case in AC-1.1 so an all-zero implementation fails |
| AC-2.1 | integration/test_report.py::test_grid_rows_are_layers_columns_are_weight_types; unit/test_layer_diff.py::test_linear_diff_pins_the_changed_linear_only | intent | the grid of 3 layers and 2 weight types has shape 3 by 2 with rows as layers, columns as weight types and one value checked; the per-Linear unit test asserts the error sits on the changed Linear only |
| AC-3.1 | unit/test_layer_swap.py::test_only_the_perturbed_layer_costs_kl | intent | one swap KL per layer (layers 0 and 1), the perturbed layer above 0.0001 and the other 0; the report side is `integration/test_report.py::test_layers_report_lists_the_swap_kl_per_layer`, which asserts the column title 'KL with only this layer from the build' |
| AC-3.2 | unit/test_layer_swap.py::test_an_identical_build_costs_nothing_anywhere | intent | an identical build gives 0 within 1e-12 on every layer; paired with the nonzero case in AC-3.1 |
| AC-4.1 | integration/test_prd003_gaps.py::test_a_quant_with_fewer_layers_is_refused_naming_the_reference_modules_it_lacks; integration/test_prd003_gaps.py::test_a_layer_count_mismatch_leaves_the_headline_report_and_says_so_in_layers_md | intent | a one-layer build against a two-layer reference raises a ValueError naming the unreached reference modules (layers.1 among them); a full run with such a quant still writes report.md with the quant's row and results.json, and layers.md reads 'Not measured: ValueError: quantized forward never reached reference modules' |
| AC-5.1 | integration/test_prd003_gaps.py::test_layer_table_lists_modules_by_local_error_with_the_largest_first | intent | the layer table of three modules lists them in descending isolated error, each row naming its layer and weight type, and the word 'sentence' does not appear in it (absence of other prose is not asserted) |
| AC-6.1 | integration/test_report.py::test_write_produces_every_file_and_round_trips | intent | results.json, kl_wikitext2.png, layers.md, layers.csv, layers.png and one heatmap.png are written and non-empty for two quants |
| AC-6.2 | integration/test_report.py::test_nmse_db_floors_a_zero_error_instead_of_minus_infinity | intent | the dB conversion of two relative errors is asserted (0.1 gives -20, 0.0 is floored to -200, never -inf) (the named test does not check images; the shared colour scale is not asserted) |
| AC-7.1 | unit/test_layer_swap.py::test_a_build_with_another_layer_layout_is_refused_and_leaves_the_reference_intact | intent | the swap meter raises an error containing 'does not fit' and the reference weights are unchanged; the report side (`integration/test_report.py::test_layers_report_says_when_swap_kl_was_not_measured`) asserts the 'Layer-swap KL: not measured' line |
| NFR-1 | integration/test_prd003_gaps.py::test_layer_analysis_reads_only_the_probe_windows_of_the_first_corpus | intent | layer analysis hands exactly 4 probe windows to the block-error meter although the corpus holds 40 |

## Known gaps

- AC-6.2 is not fully covered: the named test checks only the dB floor (0.1 gives -20, 0.0 gives -200), not the images or that the quants share colour-scale limits. The shared scale is set in `adapters/report_plots.py` (`vmin`/`vmax` from percentiles) and no test asserts it.
- No test makes scoring raise inside the layer swap, so the `finally` restore of the reference layer after a scoring error is untested (the refused-layout path is tested, AC-7.1; see ADR-0009).
