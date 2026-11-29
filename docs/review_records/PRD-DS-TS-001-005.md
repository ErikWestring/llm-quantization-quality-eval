# Review record: PRD, DS and TS 001 to 005

| Pass | Method | Date | Result |
|---|---|---|---|
| 1 | labelled adversarial self-pass against the code | 2026-11-29 | symbols, line cites, test names and AC counts checked; fixes under the two Folded headings below |
| 2 | local debate (CDBT-2030, verdict B: accept after folding fixes) | 2026-11-29 | one real defect found and folded (below); the other points were already stated in the text |
| 3 | fresh sonnet review against the code | 2026-11-29 | front matter resolves, all 169 `file::function` test references exist, every DS symbol exists except the items below |
| 4 | local review (reviewlocal prd/ds/ts, 3 samples each, no tools) | 2026-11-29 | 15 documents reviewed; findings verified against source and folded (below); several review claims were already answered in the text and were not folded |

## Folded from pass 3
- `docs/rtm.md` and `docs/README.md` list ADR-0001 to ADR-0012; TS-005 counted 41 rows, total 122.
- DS "Spawned" lines name ADR-0010 (DS-001), ADR-0005 to ADR-0007 (DS-002), ADR-0009 (DS-003), ADR-0012 (DS-004), ADR-0008 and ADR-0011 (DS-005).
- DS-001 `_noise_label` is `noise_label`; DS-002 DSN-4 does not claim there is no ADR for the cache; DS-003 names `FileReport._write_layers`.
- TS-001: PRD-001 carries 15 ACs plus NFR-1; the `gpu` and `slow` markers are used by GPU-gated tests that CI deselects.

## Folded after the first commit
- DS-002, DS-003 and DS-004 `:NNN` line cites replaced by function or symbol names; the `_no_forward` cite is now `no_forward` in `app/eval_stages.py`.
- PRD-001 body gained Purpose, Goals, Users, Non-goals (the demo's toy RTN int4 quantizer is named), Success measures and a child-PRD table.
- TS-002 and TS-003 gained Known gaps sections (checksum flip, GPU-only path, layer-swap scoring error).

## Folded from pass 4
- PRD-001: the publication gate checks the interval only; the noise-floor multiple is stated as reported, not enforced.
- DS-002: cache-key list had five items against "four fields"; fixed. Frontmatter `spawns` of DS-001 to DS-005 now matches section 10.
- DS-003: frontmatter said an out-of-memory error in the swap pass propagates; `app/layer_views.py` catches it per quant, section 6 was right, frontmatter corrected.
- PRD-002 AC-9.1: the review read "pair" as two quants against FR-5. The requirement table is rendered from the frozen spec sidecar (`test_prd_requirements_render.py`), so the wording stays; the pair is quant versus reference (`paired_diff_ci`, ΔPPL), never two quants. Recorded here, not in the body.
- TS-003: AC-6.2 coverage gap named (no test asserts the shared colour scale). TS-004: NFR-1 timing gate has no recorded baseline and is rerun, not skipped, on a loaded host.
- Not folded: PRD-003 AC-1.2 versus AC-3.2 (the text already reconciles them); PRD-005 AC-3.4 traceback versus FR-10 (the AC states the deviation on purpose).

## Folded from pass 2 (CDBT-2030)
- DS-003 failure table: `_swap_in` converts RuntimeError, IndexError and ValueError to LayoutMismatch (`app/layer_swap.py`); the row that said a layer-count mismatch is not handled was wrong and now says it refuses the swap for that quant.
- Not folded: PRD-001 reproducibility wording (FR-3 already limits it to the 1e-7 nats resolution on the same hardware); TS-004 AC-13.1 (the PRD row already says only the mean KL is recomputed); a claimed foreign DS-001 (the debate had no evidence; DS-001 is the qeval design).

## Open
- The PRD-001 spec sidecar now carries the body's wording: the toy quantizer is named in the non-goal and the constraint is one GPU for a real run (corrected on 2026-11-29 on the goal's order to align the documents exactly).
- DS-001 puts `judge_models.py` in C-4 while `TeacherIdentity` belongs with the cache (C-3); component ids skip C-5.
- Pass 4 findings not listed above were minor wording and were not individually verified.
