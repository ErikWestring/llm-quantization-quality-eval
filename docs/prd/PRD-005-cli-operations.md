# CLI and operations (PRD-005)
## Problem in context
The tool is meant to be installed and used in one command, but its jobs differ widely in cost: a CPU self-test takes seconds, a suite on a 4B model takes hours of GPU time. A setup error found late (a gated model, a full disk, an unwritable folder) throws that cost away. So the command layer owns the cheap checks that run first, and the single-line failure contract that follows. The umbrella is PRD-001; what the commands write is PRD-004.
## Evidence
Failures must surface in minutes, not after hours of GPU time.
Key terms:
- Run configuration: a file naming the reference, the quants, the corpora and the protocol, every model pinned to a revision.
- Suite: a file listing run configurations by name.
- Self-test: `qeval smoke`, with no configuration it scores a rounded copy of a tiny model on a CPU.
- Finished configuration: a run folder whose stored results parse and carry a configuration equal, field by field after parsing, to the one requested.
- Model work: loading a model's weights and running it; the metadata queries to the model hub that the gated-model check makes are not model work.
- Divergence (the "score" of the self-test): the KL divergence of the quant's next-token distribution from the reference's, defined in PRD-001; zero when the two are identical, up to float32 rounding (about 1e-7).
- Gated model: a model repository needing a licence acceptance or token.
- Failure line: the single line `error: <cause>` on standard error.
- Demo: `qeval demo`.
- Dry run: resolve revisions and check disk room only.
## Alternatives
Letting each command fail wherever the problem first appears is not done: a gated model would then surface after the reference had been cached. That rejection holds for the self-test and the suite command only; run and demo still fail at model load. Non-goal: a design in which no setup problem is checked before model loading; the self-test's GPU comparison is a post-load verification, not a pre-flight check.

<!-- requirements:start (generated from the spec file) -->

## Requirements at a glance

| id | priority | requirement |
|---|---|---|
| FR-1 | MUST | One command runs a comparison from a run configuration and leaves its run folder named after the configuration, printing the path of its report; per-layer measurement is on unless switched off. (Goal: Install and run in one command) |
| FR-3 | MUST | One command runs every configuration of a suite after smoke-checking each one (the file loads and validates, the first window of the reference is scored with normalised finite log-probs, no model is gated) and refusing duplicate configuration names, writes one run folder each plus the index, skips a configuration already finished for the identical configuration, continues past a failed configuration and then fails naming every failed one. Only PipelineError, ValueError, OSError and RuntimeError count as a failed configuration; any other exception aborts the suite; the index of the finished runs is still written. (Goal: Reproducible pinned results) |
| FR-5 | MUST | A self-test runs on a CPU with no configuration and checks that the reference scored against itself has zero divergence (KL), that a quant's divergence from the reference is above zero, that the results validate and that a report exists, printing a success line or failing with the first failing check. (Goal: Honest measurement) |
| FR-6 | MUST | The self-test given a configuration checks that the first window of the reference is scored with normalised, finite log-probs and that no model is gated, and with the GPU option also runs one real reference-versus-first-quant comparison that must have a divergence above zero. (Goal: Install and run in one command) |
| FR-7 | MUST | A CPU demo scores a locally rounded int4 copy of the reference with no download of a quantized model and writes a report with per-layer views. (Goal: Install and run in one command) |
| FR-8 | MUST | Before any model work, each of the run, suite, self-test and demo commands checks that its output and cache folders can be written, and a failed check ends the command naming the folder. The gated-model check runs up front, before any model loads, for the run, self-test and suite commands (the suite checks every configuration before the first one starts) and for the demo dry run; a full demo run meets a gated model when it is loaded, before its weights are downloaded. The checks are point-in-time probes made before the work starts; a folder that fills up or becomes unwritable afterwards is not covered. (Goal: Loud, specific failure) |
| FR-9 | SHOULD | The run command with its dry-run option prints every pinned model revision and the scoring plan without loading or writing anything, and a run whose teacher cache would not fit in the free disk room is refused before the cache is written, naming the bytes needed and free. (Goal: Loud, specific failure) |
| FR-10 | MUST | A recognized failure (any PipelineError subclass: configuration, schema, gated-model, storage, smoke-check or suite-failure error; or a full disk, an OSError with errno ENOSPC) ends a command with status 1 and one line on standard error starting with error and carrying the cause and no stack trace; any other exception, such as a GPU out-of-memory error, is not recognized and still shows its traceback. Only the single run command writes the failure of a run (recognized or not) to the run folder's FAILED.md; the suite and demo commands write none. An interrupt (KeyboardInterrupt) is not caught and writes no FAILED.md. Success ends with status 0; unusable arguments end with status 2 (the argument parser's exit code). (Goal: Loud, specific failure) |
| FR-11 | MUST | The run configurations all validate, and the suite (`qeval run-all`) lists the two headline GPU configurations (qwen3.5-4b, gemma-4-e4b). The shipped qwen3.5-4b-wikitext configuration is not in the suite and is run with the run command. (Goal: Reproducible pinned results) |
| FR-12 | SHOULD | A list command shows the run configurations available; the dry-run option of the run command (FR-9) shows the models, quants, corpora and pinned revisions of one. (Goal: Reproducible pinned results) |
| FR-13 | SHOULD | Every command's help text carries a working example, and a command given no arguments shows the list of commands. (Goal: Install and run in one command) |
| NFR-1 |  | The no-configuration self-test completes on a CPU-only machine, measured as the wall time of the command on 4 CPU cores; the test measures the pipeline on a tiny in-memory model, and the wall time with the real model is a release check. |
| NFR-2 |  | The CPU demo completes on a CPU-only machine, measured as the wall time of the command on 4 CPU cores; the test measures the pipeline on a tiny in-memory model, and the wall time with the real model is a release check. |

| AC | requirement | criterion |
|---|---|---|
| AC-1.1 | FR-1 | given a valid run configuration named alpha and an empty output folder, when the run command is invoked with layers off, then the folder alpha holds a report and the printed line is that report's path |
| AC-1.2 | FR-1 | given a valid run configuration, when the run command is invoked with per-layer measurement switched off, then the run folder holds no layer table |
| AC-1.3 | FR-1 | given a valid run configuration, when the run command is invoked without the option that switches layers off, then the run folder holds the layer table and the layer images |
| AC-3.1 | FR-3 | given a suite of two configurations, when the suite command is invoked, then each configuration has a run folder with a report, the index links both and the printed line is the index path |
| AC-3.2 | FR-3 | given a suite whose first configuration is finished with an identical configuration and whose second changed, when the suite runs, then the first is skipped and the second is rerun |
| AC-3.3 | FR-3 | given a suite of two configurations of which one fails, when the suite runs, then the other still has its report and the command fails with a message naming the failed one and the count |
| AC-3.4 | FR-3 | given a suite in which two configurations share a name, when the suite runs, then it is refused before any run starts (run_all raises a ValueError, which is not a PipelineError, so the command shows a traceback rather than the one failure line; the test covers run_all only) |
| AC-3.5 | FR-3 | given a suite file that is missing, malformed or lists something other than names, when it is loaded, then a configuration error naming the file is raised |
| AC-3.6 | FR-3 | given a suite in which one configuration names a gated model, when the suite command is invoked, then it exits with status 1 naming the gated repository before any configuration runs, and no run folder is created |
| AC-3.7 | FR-3 | given a suite of three configurations of which two fail, when the suite runs, then the command fails naming both failed configurations and the count of 2 of 3 |
| AC-3.8 | FR-3 | given a suite in which a configuration raises an exception outside PipelineError, ValueError, OSError and RuntimeError, when the suite runs, then the suite aborts at that exception, the configurations after it do not run, and the index of the finished runs is still written |
| AC-5.1 | FR-5 | given a tiny real reference and its rounded copy on a CPU, when the self-test runs, then it prints the success line and exits with status 0 |
| AC-5.2 | FR-5 | given a quant identical to the reference, when the self-test runs, then it fails with an error stating that the quant's divergence from the reference is not above zero |
| AC-5.3 | FR-5 | given a real tiny model, when the self-test checks run, then it passes each of the four no-configuration self-test checks (FR-5; the FR-6 checks belong to the self-test given a configuration): reference against itself is zero, the quant's divergence is above zero, the results validate, a report exists |
| AC-6.1 | FR-6 | given a valid configuration, when the self-test is invoked with it, then it prints the number of positions and the vocabulary size scored, and the check that the first window's log-probabilities are normalised and finite passes |
| AC-6.2 | FR-6 | given a valid configuration, when the self-test is invoked with it and the GPU option, then it also prints that the first quant was compared |
| AC-6.3 | FR-6 | given a first quant identical to the reference, when the real comparison runs, then it fails because the score is not above zero |
| AC-6.4 | FR-8 | given a configuration naming a gated quant (the id stays AC-6.4 because other documents cite it; it tests the FR-8 check at the use-case level, while AC-8.4 tests the command exit code), when the self-test runs, then it fails with that repo named before any model is loaded |
| AC-7.1 | FR-7 | given the demo configuration on a CPU, when the demo command is invoked, then the run folder holds a report and layer views |
| AC-7.2 | FR-7 | given the demo quant, when it is scored and sized, then its size is that of packed int4 weights |
| AC-8.1 | FR-8 | given an output folder that cannot be written, when each of the run, suite, self-test and demo commands is invoked, then each exits with status 1 before any model work |
| AC-8.2 | FR-8 | given a cache folder that cannot be written, when folders are prepared, then the cache folder is named in the refusal |
| AC-8.3 | FR-8 | given a path that is a file where a folder is expected, when it is checked, then it is refused and the folder's role is named |
| AC-8.4 | FR-8 | given a configuration naming a gated repo, when the self-test command runs, then it exits with status 1 and the message names the gated repo |
| AC-8.5 | FR-8 | given a gated repo, when it is about to be loaded, then it is refused and the count of download calls made is zero |
| AC-8.6 | FR-8 | given a folder that does not exist, when it is checked, then it is created and no probe file remains |
| AC-9.1 | FR-9 | given a configuration and a dry-run option, when the run command is invoked, then every pinned revision and the scoring plan are printed, nothing is loaded and nothing is written |
| AC-9.2 | FR-9 | given a disk with less free room than the teacher cache needs, when the teacher cache storage is checked, then a storage error naming the bytes needed and the bytes free is raised |
| AC-10.1 | FR-10 | given a pipeline error raised during a run, when the command ends, then the status is 1 and the output (standard error) is exactly one line, starting with error and carrying the cause, with no traceback header and no file-and-line frame lines |
| AC-10.2 | FR-10 | given a broken run configuration, when a command is invoked with it, then it exits with status 1 and one line starting with error that names the file (the test checks the status and the file name) |
| AC-10.3 | FR-10 | given a configuration path that does not exist on the command line, when a command is invoked with it, then the argument parser refuses it as a usage error with status 2, before any loading |
| AC-10.4 | FR-10 | given a configuration file that is missing or broken when it reaches the loader directly (for example as a suite entry), when it is loaded, then the message names the file |
| AC-10.5 | FR-10 | given an option the command does not define, when a command is invoked with it, then it exits with status 2 and prints its usage |
| AC-10.6 | FR-10 | given a write that fails because the disk is full, when any command meets it, then it exits with status 1 and one error line naming the file and the fix, with no stack trace; any other OSError keeps its traceback |
| AC-11.1 | FR-11 | given each shipped run configuration, when it is validated, then it validates and its name equals its file stem |
| AC-11.2 | FR-11 | given the shipped suite, when it is loaded, then it lists the two headline GPU configurations by name |
| AC-12.1 | FR-12 | given a folder of run configurations, when the list command is invoked, then each configuration's file name is printed |
| AC-13.1 | FR-13 | given the tool invoked with no arguments, when it ends, then the list of commands is printed |
| AC-13.2 | FR-13 | given the help of any command, when it is printed, then it contains an example invocation naming that command, and the example of the list command exits with status 0 |

<!-- requirements:end -->
