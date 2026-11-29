# Requirements traceability across the five PRDs

The per-AC rows live in section 8 of each test strategy (AC or NFR id, test by name, oracle, exit criterion). This page is the cross-document index: it shows that every document names its parent and where each row set lives. Edit the rows in the TS, never here.

| PRD | Design (`implements`) | ADRs cited by the design | Test strategy (`verifies`) | RTM rows in TS section 8 |
|---|---|---|---|---|
| [PRD-001](prd/PRD-001-qeval.md) | [DS-001](design/DS-001-qeval.md) | ADR-0001, ADR-0002, ADR-0003, ADR-0010 | [TS-001](tests/TS-001-qeval.md) | 16 |
| [PRD-002](prd/PRD-002-measurement.md) | [DS-002](design/DS-002-measurement.md) | ADR-0001, ADR-0002, ADR-0004, ADR-0005, ADR-0006, ADR-0007 | [TS-002](tests/TS-002-measurement.md) | 21 |
| [PRD-003](prd/PRD-003-layer-analysis.md) | [DS-003](design/DS-003-layer-analysis.md) | ADR-0009 | [TS-003](tests/TS-003-layer-analysis.md) | 11 |
| [PRD-004](prd/PRD-004-reporting.md) | [DS-004](design/DS-004-reporting.md) | ADR-0012 | [TS-004](tests/TS-004-reporting.md) | 33 |
| [PRD-005](prd/PRD-005-cli-operations.md) | [DS-005](design/DS-005-cli-operations.md) | ADR-0008, ADR-0011 | [TS-005](tests/TS-005-cli-operations.md) | 41 |

The chain per requirement is PRD FR, AC, DS section or ADR, test, as written in each design's traceability table and each TS section 8. The PRD `.spec.yaml` files carry `verified_by` for the same ACs.

## One worked chain, requirement to result

| Hop | Where |
|---|---|
| Requirement | PRD-002 AC-4.3: a mean KL whose interval is not above the floor's interval is labelled "within noise" |
| Design | DS-002 section 3 (component C-4) and DSN-2, the floor clamp |
| Decision | ADR-0002, the within-noise labels from an A/A noise floor |
| Test | `integration/test_report.py::test_a_row_inside_the_floor_is_labelled_within_noise` (TS-002 section 8, row AC-4.3) |
| Result | the "vs floor" and verdict columns of every `results/*/report.md`, for example `results/qwen3.5-4b/report.md`, where gptq-w4a16 reads 52.8x, above noise |

## AC coverage

Every acceptance criterion in the five PRDs has a row in section 8 of its test strategy (122 rows in all, the counts in the table above). A row names the test by file and function, so you can open the test behind any criterion.

ADRs: ADR-0001 (KL against the BF16 reference as the primary metric), ADR-0002 (within-noise labels from an A/A noise floor), ADR-0003 (eval-only with pinned public checkpoints), ADR-0004 (top-128 KL default, full vocabulary on a switch), ADR-0005 (BCa bootstrap over whole prompts), ADR-0006 (chunked head for full KL), ADR-0007 (self-validating teacher cache), ADR-0008 (atomic writes and torn-tail repair), ADR-0009 (layer-swap KL on the reference), ADR-0010 (layers and ports with one wiring module), ADR-0011 (room check before any download), ADR-0012 (stored windows regenerate reports), all in decisions/.
