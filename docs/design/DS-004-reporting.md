---
ds_id: DS-004
status: Approved
implements: PRD-004
requirement_mappings:
  - {ref: "PRD-004 AC-1.1", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-1"}
  - {ref: "PRD-004 AC-1.2", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-1"}
  - {ref: "PRD-004 AC-1.3", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-1"}
  - {ref: "PRD-004 AC-2.1", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-2"}
  - {ref: "PRD-004 AC-2.2", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-2"}
  - {ref: "PRD-004 AC-2.3", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-2"}
  - {ref: "PRD-004 AC-3.1", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-2"}
  - {ref: "PRD-004 AC-3.2", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-2"}
  - {ref: "PRD-004 AC-3.3", design_sections: ["DS-004 Sec 8"], component: "DS-004 C-2"}
  - {ref: "PRD-004 AC-3.4", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-2"}
  - {ref: "PRD-004 AC-4.1", design_sections: ["DS-004 DSN-1"], component: "DS-004 C-3"}
  - {ref: "PRD-004 AC-4.2", design_sections: ["DS-004 DSN-1"], component: "DS-004 C-3"}
  - {ref: "PRD-004 AC-5.1", design_sections: ["DS-004 DSN-1"], component: "DS-004 C-3"}
  - {ref: "PRD-004 AC-5.2", design_sections: ["DS-004 DSN-1"], component: "DS-004 C-3"}
  - {ref: "PRD-004 AC-5.3", design_sections: ["DS-004 DSN-1"], component: "DS-004 C-3"}
  - {ref: "PRD-004 AC-5.4", design_sections: ["DS-004 DSN-1"], component: "DS-004 C-3"}
  - {ref: "PRD-004 AC-6.1", design_sections: ["DS-004 DSN-2"], component: "DS-004 C-4"}
  - {ref: "PRD-004 AC-6.2", design_sections: ["DS-004 DSN-2"], component: "DS-004 C-4"}
  - {ref: "PRD-004 AC-6.3", design_sections: ["DS-004 DSN-2"], component: "DS-004 C-4"}
  - {ref: "PRD-004 AC-7.1", design_sections: ["DS-004 DSN-3"], component: "DS-004 C-5"}
  - {ref: "PRD-004 AC-7.2", design_sections: ["DS-004 DSN-3"], component: "DS-004 C-5"}
  - {ref: "PRD-004 AC-7.3", design_sections: ["DS-004 DSN-3"], component: "DS-004 C-5"}
  - {ref: "PRD-004 AC-8.1", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-6"}
  - {ref: "PRD-004 AC-8.2", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-6"}
  - {ref: "PRD-004 AC-9.1", design_sections: ["DS-004 Sec 8"], component: "DS-004 C-9"}
  - {ref: "PRD-004 AC-10.1", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-7"}
  - {ref: "PRD-004 AC-10.2", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-7"}
  - {ref: "PRD-004 AC-10.3", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-7"}
  - {ref: "PRD-004 AC-11.1", design_sections: ["DS-004 Sec 3"], component: "DS-004 C-8"}
  - {ref: "PRD-004 AC-11.2", design_sections: ["DS-004 Sec 8"], component: "DS-004 C-8"}
  - {ref: "PRD-004 AC-12.1", design_sections: ["DS-002 DSN-3"], component: "DS-002 C-3 (the seeded bootstrap interval, `bootstrap_mean_ci`; owned by DS-002, not defined here)"}
  - {ref: "PRD-004 AC-13.1", design_sections: ["DS-004 Sec 8"], component: "DS-004 C-3"}
components:
  - {id: C-1, name: OutputCheck, responsibility: "verify_written (adapters/platform/preflight.py) raises OutputMissing naming every missing or empty file of REQUIRED_OUTPUTS = report.md, results.json, per_window.parquet (constant defined at app/layer_views.py); it runs inside run_report before the layer views are written, so layers.md and the images are not checked (image presence is unverified); run_all uses it as part of its finished-test (`_is_finished`, app/run_all.py:41)"}
  - {id: C-2, name: ReportRenderer, responsibility: "report text from the stored results alone: tables in configured order, floor, per-quant notes, caveats, environment"}
  - {id: C-4, name: RecordReader, responsibility: "load_results (adapters/results_store.py) and read_per_window (adapters/per_window_store.py) read stored records. Only results.json carries a version (`schema_version` check in core/results.py); the per-window file has only a column-name check (per_window_store.py). Unreadable and unsupported-version are not distinguished: a validator ValueError (such as `Results._consistent`) is wrapped by pydantic into a ValidationError, which `load_results` turns into SchemaMismatch (results_store.py; it catches OSError, UnicodeDecodeError and ValidationError, results_store.py:17); SchemaMismatch carries only the path and the validation text, no reason field, and run_all treats every SchemaMismatch alike. The AC-6.3 consistency answer is `Results._consistent` (core/results.py: version equality, quant order, floors and scores coverage); the version check is reached only when the stored shape still parses, because an old file with changed fields fails first as a generic field ValidationError, so the unsupported-version message is best-effort"}
  - {id: C-5, name: AtomicWriter, responsibility: "write_bytes_atomic (adapters/platform/atomic_write.py: unique temp file, fsync, os.replace) covers results.json, report.md, layers.md, INDEX.md and FAILED.md. Images are written directly by fig.savefig (adapters/report_plots.py), and per_window.parquet is written to a unique temp name `<name>.<pid>.<uuid12>.partial` (partial_path, adapters/platform/atomic_write.py:60-62) and renamed with no fsync (adapters/per_window_store.py:62-67), so an interrupted process leaves a stale .partial beside an intact earlier file, and only a power loss before the data reaches disk can tear it; a crash can leave a torn image; there is no atomicity across files"}
  - {id: C-6, name: RunLogger, responsibility: "configure_logging (app/logging_setup.py) validates the level and logs to stderr, plus an optional user-placed --log-file (cli/main.py); the only revision log is one line per model load (adapters/hf_model.py)"}
  - {id: C-7, name: FailureNote, responsibility: "app/wiring.py run_and_write catches Exception only, calls write_failed_report (adapters/report.py) to write FAILED.md (marked possibly partial) and re-raises; a successful run_and_write removes it. An interrupted run (KeyboardInterrupt) leaves no note, and a failure inside write_failed_report would replace the original error (wiring.py except block; Python chains it as `__context__`); run_all calls run_and_write in its loop, so FAILED.md is written on a failed config and cleared on a later success. AC-10.2 is carried by the unlink after a successful run_and_write (app/wiring.py); AC-10.3 holds because only Exception is caught"}
interfaces:
  - {name: FileReport.write, kind: method, signature: "adapters/report.py (results: Results, layer_diffs: dict[str, LayerDiff] | None) -> Path; writes results.json, report.md and the images, returns the path of report.md; text files are atomic, images are not"}
  - {name: load_results, kind: function, signature: "adapters/results_store.py (path: Path) -> Results; raises SchemaMismatch naming the file"}
  - {name: regenerate_report, kind: function, signature: "app/regenerate.py `regenerate_report(run_dir: Path) -> Path`; raises SchemaMismatch (unreadable or unsupported results.json, per-window rows missing or mean differing) and the per-window reader's errors; rewrites its outputs from the stored files, so the text files (results.json, report.md) come out the same on a repeat over an unchanged folder; byte-identical PNGs are not established and no test repeats a regeneration"}
  - {name: write_index and write_failed_report, kind: functions, signature: "adapters/report.py `write_index(results_root: Path) -> Path` (rewrites INDEX.md whole, repeat-safe) and :249 `write_failed_report(directory: Path, run_name: str, error: BaseException) -> Path` (creates the directory, overwrites FAILED.md, repeat-safe)"}
data_models:
  - {name: Results, stored_or_sent: true, on_shape_change: reject}
  - {name: WindowRow, stored_or_sent: true, on_shape_change: "column names are checked on read (adapters/per_window_store.py); no version field, so a changed dtype or meaning is not rejected"}
decisions:
  - id: DSN-1
    question: "what the report is rendered from"
    reversibility: type-2
    options:
      - {name: "stored results and per-window record only", wins_if: "a report must be reproducible without a GPU"}
    chosen: "stored results and per-window record only (no alternative survives: live objects of the run cannot serve PRD-004 FR-4, which requires regeneration from stored files)"
    trade_offs: "everything the report shows must be stored; the cross-check only confirms one mean KL per quant and corpus against the per-window file, every other figure is re-serialised from results.json and not recomputed; recorded as type-2 with no ADR: the renderer can be re-pointed without touching stored data; reverse if a figure must exist that results.json cannot hold"
  - id: DSN-2
    question: "how a stored record of another version is treated"
    reversibility: type-2
    options:
      - {name: "refuse with an error naming the file", wins_if: "silent migration could change numbers"}
      - {name: "migrate on read", wins_if: "old runs must stay readable"}
    chosen: "refuse with an error naming the file (the intended pick; the suite behaviour differs and is still undecided, see trade_offs)"
    trade_offs: "old runs need a tool of their version; migration loses because it could change published numbers. No ADR owns this pick; recorded as type-2 because the reader can change; reverse if old runs must stay readable."
  - id: DSN-3
    question: "how output files are written"
    reversibility: type-2
    options:
      - {name: "write a temporary file then rename", wins_if: "a crash must never leave a partial file"}
      - {name: "write in place", wins_if: "files are small and crashes are rare"}
    chosen: "write a temporary file then rename"
    trade_offs: "needs a same-folder temp file and an fsync per write (cost not measured); in-place loses because an interrupted write destroys the earlier version; applied unevenly (see C-5): the wins_if holds for the text files (results.json, report.md, layers.md, INDEX.md, FAILED.md) but not for the images (fig.savefig) or per_window.parquet (renamed from a unique .partial name with no fsync: survives a process crash, not a power loss), so PRD-004 FR-7 is met for text files only"
failure_modes:
  - {interface: FileReport.write, trigger: "write interrupted", detection: "rename never happens (text files only)", behaviour: "earlier text file kept; an image can be torn; the per-window file keeps its earlier version and may leave a stale .partial", blast_radius: "that file"}
  - {interface: load_results, trigger: "unreadable file or unsupported schema version", detection: "validation on read", behaviour: "schema error naming the file; a non-UTF-8 file is caught too (load_results catches OSError, UnicodeDecodeError and ValidationError, adapters/results_store.py:17) and raises SchemaMismatch", blast_radius: "that run folder"}
  - {interface: verify_written, trigger: "report.md, results.json or per_window.parquet missing or empty after the headline write (checked before the layer views are written)", detection: "output check of three files", behaviour: "OutputMissing names every file; run_and_write catches it, writes FAILED.md and re-raises (run_all calls run_and_write)", blast_radius: "that run"}
  - {interface: regenerate_report, trigger: "per-window mean differs from results.json", detection: "app/regenerate.py", behaviour: "error, no report written", blast_radius: "that regeneration"}
  - {interface: write_per_window, trigger: "per-window file with no rows", detection: "ValueError at adapters/per_window_store.py", behaviour: "run fails", blast_radius: "that run"}
  - {interface: run_report, trigger: "layer views fail after the output check passed", detection: "exception after app/layer_views.py", behaviour: "headline report and results kept; FAILED.md written by the wiring", blast_radius: "layer views"}
  - {interface: write_failed_report, trigger: "writing FAILED.md itself raises (for example a full disk), or the run is interrupted by KeyboardInterrupt", detection: "exception inside the except block of app/wiring.py run_and_write", behaviour: "the new exception replaces the original one (the original stays as __context__); an interrupted run leaves no FAILED.md", blast_radius: "that run folder"}
nfr_mechanisms:
  - {nfr_id: NFR-1, mechanism: "regeneration reads stored files only and loads no model; structural only, no test or import contract enforces it (Sec 7)"}
dependencies: []
observability_hooks:
testing_hooks: ["TS-004"]
spawns: [ADR-0012]
verified_by: [TS-004]
---
# Reporting design (DS-004)

## 1. Implements

PRD-004: every run leaves a complete, reproducible record, fails loudly, and can have its report rebuilt from the stored files.

## 2. AC coverage map

| AC id | Design answer (section) |
|---|---|
| AC-1.1 to AC-1.3 | output check, Sec 3 |
| AC-2.1 to AC-3.2, AC-3.4 | report renderer, C-2 |
| AC-3.3 | generated statement of what the numbers show, Sec 8 |
| AC-4.1, AC-4.2, AC-5.1 to AC-5.4 | regeneration from stored files, DSN-1 |
| AC-6.1 to AC-6.3 | record reader, DSN-2; AC-6.3 consistency by `Results._consistent` (C-4) |
| AC-7.1 to AC-7.3 | atomic writer, DSN-3 |
| AC-8.1, AC-8.2 | run logger C-6, implemented (log file option, level check) |
| AC-9.1 | run-folder log and phase timings, C-9, Sec 8 |
| AC-10.1 to AC-10.3 | failure note, C-7 |
| AC-12.1 | bootstrap interval repeatability: mechanism in DS-002 DSN-1 |
| AC-13.1 | full recompute from per-window data, C-3, Sec 8 |
| AC-11.1 | run index, C-8 |
| AC-11.2 | newest-first order, Sec 8 |

## 3. Proposed design

The run writes the headline report (report.md, results.json, images), then per_window.parquet, then runs the output check. When layers are enabled, it then calls the report writer again (app/layer_views.py). results.json and report.md are re-written from the same results and carry no layer sections or link to them; the layer views land only in layers.md and the PNGs (adapters/report.py). The report renderer reads only stored data, so the same code serves the run and the regeneration command. Regeneration drops the layer views.

```mermaid
flowchart LR
  run([run]) -->|"text files, atomic"| C5["C-5 AtomicWriter"]
  run -->|"images and per-window parquet, not atomic"| files
  C5 --> files([report, results, per-window])
  files --> C1["C-1 OutputCheck"]
  files -->|"regeneration path"| C3["C-3 Regenerator"]
  C3 -->|"calls"| C4["C-4 RecordReader"]
  C3 --> C2["C-2 ReportRenderer"]
  run --> C6["C-6 RunLogger"]
  run --> C7["C-7 FailureNote"]
  files --> C8["C-8 RunIndex"]
```

The C-8 edge is drawn from the stored folders, not from a single run: the index is written only by `run_all` (C-8).

## 4. Interfaces & data shapes

| Name | Kind | Shape |
|---|---|---|
| FileReport.write | method | results and optional layer diffs in; path of report.md out |
| load_results | function | path in; results out or a schema error naming the file |
| Results, WindowRow | stored | results.json is versioned; the per-window file only has a column check |

## 5. Decisions

DSN-1 what the report is rendered from: Pick stored files only because regeneration needs no GPU.
DSN-2 another schema version: Pick refuse because migration could change numbers.
DSN-3 how files are written: Pick temporary file then rename because a crash must not destroy an earlier version.

## 6. Failure modes

| Interface | Trigger | Detection | Behaviour | Blast radius |
|---|---|---|---|---|
| FileReport.write | interrupted write | rename not done (text files) | earlier file kept; images may be torn | that file |
| load_results | bad file or version | validation | schema error naming the file; a results.json that is not valid UTF-8 raises SchemaMismatch too, because `load_results` catches OSError, UnicodeDecodeError and ValidationError (adapters/results_store.py) | that run folder |
| verify_written | missing or empty output after the headline write, before the layer views | output check of three files; images and layers.md are not checked | OutputMissing names every file; run_and_write writes FAILED.md and re-raises | that run |
| write_per_window | per-window file with no rows | ValueError (`adapters/per_window_store.py`) | run fails | that run |
| write_failed_report | FAILED.md write raises, or KeyboardInterrupt | exception inside the except block of `run_and_write` | the new error replaces the original (kept as `__context__`); an interrupt leaves no FAILED.md | that run folder |
| regenerate_report | per-window mean differs | cross-check | error | that regeneration |
| run_report | layer views fail after the output check passed | exception after `verify_written` (app/layer_views.py) | headline report and results kept; FAILED.md written by the wiring | layer views |
| run_all | a config fails with an exception outside PipelineError, ValueError, OSError and RuntimeError (`_is_finished` runs inside the try, so its errors are caught the same way) | the except tuple in `run_all` (app/run_all.py:51-69) | the suite stops at that config and the exception propagates; write_index is in a `finally` and always runs, so INDEX.md is written; no SuiteFailed summary is raised for that exception | the remaining configs |
| run_all | old-version folder | SchemaMismatch from `_is_finished` (a PipelineError, app/run_all.py:25-33) | caught by the except tuple | that config is logged as failed, its folder is kept, SuiteFailed names it | that run folder |
| run_all | results.json exists and parses with an equal config, but per_window.parquet or the layer views are missing (a run killed or failed after the headline write; `run_report` writes results.json first, app/layer_views.py) | `_is_finished` calls `verify_written(directory, REQUIRED_OUTPUTS)` and checks LAYERS_CSV when the suite asks for layer views (app/run_all.py:37-44) | `_is_finished` returns False and the folder is re-run; `run_and_write` writes FAILED.md on a failure and clears it on success | that run folder |

Failure path: The report cannot be written.

```mermaid
sequenceDiagram
    participant W as wiring.run_and_write
    participant R as run_report
    participant F as write_failed_report
    W->>R: write the headline report
    R--xW: error (for example OutputMissing)
    W->>F: write FAILED.md under the run folder
    F--xW: if this write fails too, the new error replaces the original
    W--xW: re-raise
```

## 7. Cross-cutting

| NFR (PRD id) | Mechanism | Where measured |
|---|---|---|
| NFR-1 | none enforced; structural only: `app/regenerate.py` imports no model port or loader, so regeneration loads no model unless a change adds one; no test or import contract asserts it | not measured. PRD-004 NFR-1 states a design-intent threshold of at most 30 s for a two-quant, three-corpus run on a CPU-only machine; there is no timing check. `read_per_window` builds Python lists per row (adapters/per_window_store.py), so cost grows with the rows read (windows times arms) |

## 8. Risks & assumptions

"Blocking? no" means the behaviour stands and the open item waits for a decision; nothing is held back.

| Item | Owner | Blocking? | Resolve-by |
|---|---|---|---|
| Layer views are not rebuilt from stored records (PRD-004 non-goal) | DS-004 C-3 | no | not built |
| AC-3.2 caveats are rendered, but no test asserts them under a caveats heading | DS-004 C-2 | no | open |
| AC-11.2 index is alphabetical, not newest first | DS-004 C-8 | no | open |
| Images and the per-window file are not written atomically; run_all reruns over old-version folders | DS-004 C-5 | no | open |
| Single-writer assumption: one process writes a given run folder at a time; the source has no lock, so `qeval report` during a `run_all` on the same folder is unspecified | DS-004 C-5 | no | open |

## 9. Boundaries -- NOT touched

Measurement, layer measurement, command line parsing.

## 10. Spawned: ADR-0012
