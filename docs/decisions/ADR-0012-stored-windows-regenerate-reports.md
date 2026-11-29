# ADR-0012: Per-window results are stored so a report regenerates without a GPU

## Context and problem statement
Report layout, plots and wording change far more often than the numbers do. If the report could only be produced by a run, every wording fix would cost GPU hours, and a published number could not be re-derived from its stored data.

## Considered options
- A. Store only the summary numbers: small, a changed interval or plot needs a rerun.
- B. Store every window's scores next to a strictly validated summary (chosen).

## Decision
We will use option B.

- `adapters/per_window_store.py` writes `per_window.parquet`: every window's KL, top-1 agreement and NLL.
- `core/schema.py` models are frozen with `extra="forbid"` (`ConfigDict(frozen=True, extra="forbid")`), and `results.json` is read back by `adapters/results_store.py` into the validated `Results` model. A file that fails validation raises `SchemaMismatch`; an old or foreign file is never half-read.
- `app/regenerate.py` rebuilds the report and tables from the stored files alone, so the `report` command needs no model and no GPU.
- `results.json` holds each score with its noise-floor multiple (`times_floor`), so a regenerated row shows the multiple without the per-window file; the per-window file feeds the interval and the tables.
- The results carry the protocol (including `kl_method`, see ADR-0004), so a stored number states how it was made.

## Consequences
- A report change is minutes on a laptop; a recomputed interval equals the original when the data is the same (ADR-0005).
- A schema change is a visible break: old results raise `SchemaMismatch` until regenerated.
- Per-window files add disk beside each result.

## Confirmation
- `tests/unit/test_per_window_store.py` -- the parquet round trip.
- `tests/unit/test_schema.py` -- frozen models, extra keys refused.
- `tests/integration/extra/test_regenerate.py` and `tests/integration/test_report.py` -- reports rebuilt from stored results; `SchemaMismatch` on a bad file.
Run: `nice -n 19 make check`.
