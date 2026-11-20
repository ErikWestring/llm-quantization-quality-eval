# Reporting and reproducibility (PRD-004)
## Problem in context
A quantization table is only as good as the data behind it. A run on a large model takes hours of GPU time, so a table that cannot be rebuilt from stored data cannot, in practice, be audited. The run folder therefore stores the per-window values next to the aggregate record, and the report is rendered from the aggregate record alone. The per-window file is a consistency gate on regeneration (its per-quant, per-corpus mean KL must match the record within a relative 1e-6), and regeneration re-serialises the aggregate record from what it loaded, so its measured values are unchanged and only hand edits to the file are lost. The umbrella is PRD-001; invoking these behaviours from the command line is PRD-005.
## Evidence
Key terms:
- Run folder: the one directory a single run writes all its outputs into.
- Report: the human-readable file in the run folder (`report.md`).
- Results record: the schema-validated aggregate result (`results.json`).
- Per-window record: per-window KL, top-1 agreement and NLL for every quant and corpus (`per_window.parquet`).
- Regenerate: rebuild the report from the results record and per-window record alone (`qeval report RUN_DIR`).
- Noise floor: mean KL of the reference scored against itself (the A/A repeat at a second batch size, PRD-002).
- Multiple of the noise floor: a quant's mean KL divided by the noise floor's mean KL, shown as `N.Nx` (above 10,000 as a bound).
- Failed run: a single run (`qeval run`) that raised an exception other than an interrupt before writing all three outputs (`results.json`, `report.md` and `per_window.parquet`).
- Interrupted write: a write that did not finish; it leaves the previous file or nothing.
## Alternatives
Regenerating the report by rerunning the evaluation was considered and is not done: it needs the GPU and the model downloads, which defeats checking by a third party. Non-goal: any "rerun to verify" path as the only route to a report, and any path that needs the GPU, the model weights or live in-run objects.

<!-- requirements:start (generated from the spec file) -->

## Requirements at a glance

| id | priority | requirement |
|---|---|---|
| FR-1 | MUST | A successful run leaves in its run folder a report, a results record and a per-window record, and the run fails if any of the three is missing or empty. (Goal: Reproducible pinned results) |
| FR-2 | MUST | The report shows, per corpus, each quant's measured values with confidence intervals and as a multiple of the noise floor, in the order the quants were configured, with a disclaimer that a lower value does not make a quant better, and never ranks or recommends. (Goal: Honest measurement) |
| FR-3 | MUST | The report states the reference revision, the noise floor, the notes attached to each quant, the caveats that fired and the software environment of the run. (Goal: Honest measurement) |
| FR-4 | MUST | A report can be regenerated from a run folder with no GPU and no download, and the regenerated report states the same measured values as the original. (Goal: Reproducible pinned results) |
| FR-5 | MUST | Regeneration refuses a run folder whose per-window record is absent, damaged, lacks a configured quant or corpus, or disagrees with the results record, and names the problem. (Goal: Loud, specific failure) |
| FR-6 | MUST | A stored record that is unreadable, of an unsupported schema version, or inconsistent with its run configuration (a configured corpus missing, quants not in configured order) is refused with an error naming the file. The suite runner is the exception: it treats such a results record as not finished and reruns the config over the old folder. (Goal: Loud, specific failure) |
| FR-7 | MUST | Every text output file (report, results record, layer table, index, FAILED note) is written whole or not at all: an interrupted or failed write leaves no partial file and keeps any earlier version. (Goal: Reproducible pinned results) |
| FR-8 | MUST | Every command logs its events at a chosen level to the console and optionally to a file, and an unknown level is refused. (Goal: Loud, specific failure) |
| FR-9 | MUST | Every run writes a log (run.jsonl) in its own run folder with one timestamped record per log event, including every resolved model revision and every error with context before it is raised. (Goal: Loud, specific failure) |
| FR-10 | MUST | A single run (`qeval run`) that raises an exception still leaves a FAILED note in its run folder holding the error and its traceback, and a later successful single run in the same folder removes the note; an interrupt such as Ctrl-C (KeyboardInterrupt, SystemExit) leaves no note. If writing the note itself fails, that error masks the original one. The suite runner neither writes nor clears a note. (Goal: Loud, specific failure) |
| FR-11 | SHOULD | An index lists every run folder that holds a report, one entry each with a link, in alphabetical order of folder name, written by the suite run. (Goal: Reproducible pinned results) |
| FR-12 | SHOULD | The bootstrap intervals are deterministic: the same per-window values always give the same interval, because the resampling uses the configured seed, which defaults to 0. (Goal: Reproducible pinned results) |
| FR-13 | SHOULD | A third party can recompute the mean KL of every quant and corpus in the results record from the per-window file alone. (Goal: Reproducible pinned results) |
| NFR-1 |  | Regenerating a report from a stored run costs seconds, not a model load. The test times a regeneration of a two-quant, two-corpus run (the two corpora the tool supports) with fake ports on the machine that runs the suite; it does not control the machine class. |

| AC | requirement | criterion |
|---|---|---|
| AC-1.1 | FR-1 | given a run configured with two quants that completes, when the run folder is listed, then the report, the results record and the per-window record are all present and non-empty |
| AC-1.2 | FR-1 | given a run folder in which one required output is absent or zero bytes, when the outputs are verified at the end of the run, then the run fails with an error naming every missing or empty file |
| AC-1.3 | FR-1 | given a completed run, when the per-window record is read back, then it holds every arm, corpus and window value in the order written |
| AC-2.1 | FR-2 | given a run with quants configured in a given order, when the report is rendered, then the quant rows appear in the configured order, not sorted by any measured value |
| AC-2.2 | FR-2 | given a rendered report, when its text is searched for the disclaimer, then the one disclaimer paragraph is present: quants are tuned for different goals and a lower KL does not make one better |
| AC-2.3 | FR-2 | given a quant whose interval is given as an estimate with a lower and an upper bound, when an interval whose bounds are out of order is supplied, then validation rejects it and no report is written |
| AC-3.1 | FR-3 | given a completed run with a configured reference and a measured environment, when the report is rendered, then it contains the reference revision, the noise floor per corpus and the environment line |
| AC-3.2 | FR-3 | given a run with a caveat recorded in its results, when the report is rendered, then the caveat appears under a caveats heading, and a run without caveats has no such heading |
| AC-3.3 | FR-3 | given a finished report, when its sections are listed, then its headings are the run name, one section per corpus (each with its mean-KL image), the caveats when any fired, and the environment, with the disclaimer between the run name and the first corpus; it holds no generated statement of what the numbers show and no section linking the other files of the run |
| AC-3.4 | FR-3 | given a run with two or more quants, when the report is rendered, then it holds one table per corpus with a row per quant, each row with its intervals and noise-floor multiple, and no table that relates quants to each other |
| AC-4.1 | FR-4 | given a run folder written by a completed run, when the report is regenerated, then the report file, the results record and the per-corpus images are rewritten in place (the layer views are not rebuilt, OQ-1), every measured value equals the original report's, and the command exits with status 0 |
| AC-4.2 | FR-4 | given a run folder and a machine with no GPU, when the report is regenerated, then no model is loaded and nothing is downloaded, and the report equals the original |
| AC-5.1 | FR-5 | given a run folder with no per-window record, when regeneration is requested, then it exits non-zero with a message naming the missing file and leaves the report unchanged |
| AC-5.2 | FR-5 | given a per-window record copied from another run, when regeneration is requested, then it exits non-zero with a message naming the disagreeing quant and corpus |
| AC-5.3 | FR-5 | given a per-window record with no rows for one configured quant, when regeneration is requested, then it exits non-zero with a message naming the missing quant |
| AC-5.4 | FR-5 | given a per-window record that is corrupt or has other columns, when it is read, then a schema error naming the file is raised |
| AC-6.1 | FR-6 | given a results record that is not valid JSON, when it is loaded, then a schema error naming the file is raised |
| AC-6.2 | FR-6 | given a results record carrying another schema version, when it is validated, then it is refused (the suite runner instead treats it as not finished and reruns the config) |
| AC-6.3 | FR-6 | given a results record whose scores omit a configured corpus, or whose quants do not follow the config, when it is validated, then it is refused |
| AC-7.1 | FR-7 | given a file write that completes, when the folder is listed, then the file holds exactly the bytes written and no temporary file remains |
| AC-7.2 | FR-7 | given an existing file and a write whose final rename fails, when the write is attempted, then the old file is unchanged and the temporary file is removed |
| AC-7.3 | FR-7 | given a per-window write that completes, when the folder is listed, then only the per-window file is present and no .partial file remains (the interrupted case is not tested: a crash mid-write can leave a .parquet.partial file) |
| AC-8.1 | FR-8 | given a command run with a log file chosen, when it finishes, then the file exists, its directory was created if absent, and it holds the run's log records |
| AC-8.2 | FR-8 | given a log level name that is not a known level, when logging is configured, then a value error naming the level is raised |
| AC-9.1 | FR-9 | given a completed run, when its run folder is listed, then run.jsonl holds one timestamped record (time, level, logger, message) per log event of the run, among them the scoring of the reference and of each quant per corpus and every model load with its resolved revision; phases carry no separate start, end or duration record |
| AC-10.1 | FR-10 | given a run that raises a pipeline error after its folder was created, when the run folder is listed, then a FAILED note holds the error message and its traceback and the error still reaches the caller |
| AC-10.2 | FR-10 | given a run folder that holds a FAILED note, when a later successful single run completes in the same folder, then the FAILED note is gone |
| AC-10.3 | FR-10 | given a single run interrupted by Ctrl-C, when the run folder is listed, then no FAILED note exists (KeyboardInterrupt and SystemExit both) |
| AC-11.1 | FR-11 | given a results folder with two run folders that each hold a report, when the index is written, then it contains a link to each report and no entry for a folder without a report |
| AC-11.2 | FR-11 | given two run folders whose names sort in the opposite order to their creation, when the index is written, then the entries follow the alphabetical order of the folder names, not the time the runs finished |
| AC-12.1 | FR-12 | given one array of per-window values, when the bootstrap interval is computed twice with the same seed, then both intervals are identical (that a different seed changes the value is not tested) |
| AC-13.1 | FR-13 | given a run folder whose results record holds a mean KL per quant and corpus, when the mean is recomputed from the per-window file, then it equals the stored mean within a relative 1e-6, the tolerance of the mean-KL check that ships; the other aggregates (quantiles, same-top-1 rate, perplexity change) are not recomputed by the code or the test |

<!-- requirements:end -->
