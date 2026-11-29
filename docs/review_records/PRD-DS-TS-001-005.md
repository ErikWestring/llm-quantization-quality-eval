# Review record: PRD, DS and TS 001 to 005

| Pass | Reviewer | Date | Result |
|---|---|---|---|
| 1 | labelled adversarial self-pass | - | not run on these sets in this round |
| 2 | local debate | - | not run |
| 3 | fresh sonnet review against the code | 2026-11-29 | front matter resolves, all 169 `file::function` test references exist, every DS symbol exists except the items below |
| 4 | local review | - | not run |

## Folded from pass 3
- `docs/rtm.md` and `docs/README.md` list ADR-0001 to ADR-0012; TS-005 counted 41 rows, total 122.
- DS "Spawned" lines name ADR-0010 (DS-001), ADR-0005 to ADR-0007 (DS-002), ADR-0009 (DS-003), ADR-0012 (DS-004), ADR-0008 and ADR-0011 (DS-005).
- DS-001 `_noise_label` is `noise_label`; DS-002 DSN-4 no longer claims there is no ADR for the cache; DS-003 names `FileReport._write_layers`.
- TS-001: PRD-001 carries 15 ACs plus NFR-1; the `gpu` and `slow` markers are used by GPU-gated tests that CI deselects.

## Folded after the first commit
- DS-002, DS-003 and DS-004 `:NNN` line cites replaced by function or symbol names; the `_no_forward` cite is now `no_forward` in `app/eval_stages.py`.
- PRD-001 body gained Purpose, Goals, Users, Non-goals (the demo's toy RTN int4 quantizer is named), Success measures and a child-PRD table.
- TS-002 and TS-003 gained Known gaps sections (checksum flip, GPU-only path, layer-swap scoring error).

## Open
- The spec sidecar `PRD-001-qeval.spec.yaml` still says "Quantizing models (never)" and "at most two GPUs"; the sidecar is not edited here, the body is the corrected statement.
- DS-001 puts `judge_models.py` in C-4 while `TeacherIdentity` belongs with the cache (C-3); component ids skip C-5.
- TS-001, TS-004 and TS-005 have no Known gaps section yet.
- Passes 1, 2 and 4 are not run.
