# Quality evaluation of quantized LLMs (PRD-001)

## Purpose

`qeval` measures how much quality a quantized LLM checkpoint loses relative to its BF16 reference and states whether that loss exceeds measurement noise. The purpose is to keep readers from ranking checkpoints on differences that noise could explain.

This document defines the scope and goals of the tool. PRD-002 to PRD-005 specify measurement, layer analysis, reporting and the command-line interface.

## Problem in context

Quantized checkpoints are commonly ranked by a single number each, and even a small gap is taken as a meaningful difference. Such a number has two weaknesses. It does not show whether the measurement noise is as large as the gap. Perplexity, the usual choice, can also miss damage to the output distribution. A reader choosing a checkpoint needs its loss against the reference and the uncertainty of that loss, reported together.

## Goals

1. Every quality metric is reported with its uncertainty, and each loss is classified as within or above the noise floor.
2. Divergence from the reference distribution and top-1 agreement are the primary metrics; perplexity is secondary.
3. Results are reproducible: model and dataset revisions are pinned and the environment is recorded. Reports can be regenerated without a GPU. Rerunning on the same hardware yields the same results.
4. Known limitations of the measurement are stated alongside the results they affect.
5. All completed results are reported, including null and negative ones.
6. A clean checkout produces a demo report with one installation step and one command.

## Users

- A practitioner choosing between quantized checkpoints of one model.
- A reader of the published results who wants to rerun a row from pinned inputs.
- A maintainer who wants to run a self-test, needing no GPU and no download, before spending GPU time.

## Non-goals

- Quantizing the checkpoints under evaluation: the tool scores checkpoints that already exist. The only quantizer in the code is the toy round-to-nearest int4 that builds the CPU demo's stand-in model.
- Serving, throughput or latency measurement.
- Task-accuracy benchmarks such as multiple-choice suites.
- Declaring a winner across checkpoints or model families: each checkpoint is scored against the reference only.

## Success measures

- Every published result includes a confidence interval and a noise-floor multiple (SM-1). A run with a missing interval is not published; a missing noise-floor multiple does not block publication.
- The self-test and the demo run on a clean checkout with no GPU and exit zero (AC-6.1, AC-6.2).
- Real runs exist for Qwen3.5-4B and Gemma 4 E4B under `results/`; those are the baseline SM-1 refers to.

## Child PRDs

| PRD | Covers |
|---|---|
| PRD-002 | the divergence, interval and noise-floor measurement |
| PRD-003 | per-layer analysis of where a build loses quality |
| PRD-004 | the report, stored results and reproducibility |
| PRD-005 | the commands, configs, preflight checks and failure behaviour |

## Scope and terms

Scope: runnable examples for common community quantizations of Qwen3.5-4B and Gemma 4 E4B, and a Qwen3.5-0.8B CPU demo that quantizes on the fly. Only public checkpoints are used; the tool never trains or fine-tunes.

Terms:
- Reference: the BF16 checkpoint of the model a quantized checkpoint was made from.
- Divergence: how far a checkpoint's next-token distribution is from the reference's, averaged over evaluation tokens.
- Noise floor: how much the reference differs from itself when scored at a different batch size (the cached log-probabilities at batch size 1 against a second scoring at a larger one). Weights and tokens are identical; only the order of floating-point operations changes. This is not rerun variation, since reruns on the same hardware are deterministic. The smallest value it can take is 1e-7 nats, the precision of the stored float32 log-probabilities.
- Within noise: a checkpoint whose divergence interval starts at or below the upper end of the noise floor's interval.

## Alternatives

A table of perplexity alone was rejected. It can miss damage to the output distribution and gives no estimate of noise.

<!-- requirements:start (generated from the spec file) -->

## Requirements at a glance

| id | priority | requirement |
|---|---|---|
| FR-1 | MUST | For every quantized checkpoint and every evaluation corpus, the run reports mean divergence from the reference, top-1 agreement with the reference and the perplexity change, each with a 95% confidence interval. |
| FR-2 | MUST | Every reported divergence is shown as a multiple of the measured noise floor (the batch-composition spread of the reference) and labelled within or above noise. The tool scores each checkpoint against the reference only; it does not compare or rank checkpoints with one another. |
| FR-3 | MUST | A run records the pinned revision of every model and dataset and the environment it ran in, and rerunning the same configuration on the same hardware yields the same numbers, to within the 1e-7 nats resolution of the stored float32 log-probabilities. The noise floor bounds a different quantity: the spread under changed batch composition. |
| FR-4 | MUST | The report states the known limits of the measurement next to the numbers they qualify, states the protocol used (context length, stride, token count, precision). |
| FR-5 | MUST | A checkpoint that completes scoring stays in the report with its numbers, whatever they are, including a loss within the noise floor. A checkpoint whose scoring raises fails the whole run, which writes a failure note and no report. |
| FR-6 | MUST | A clean checkout reaches a complete demo report from one install and one command, with a self-test that needs no GPU and no model download. A real run additionally needs its configured checkpoints. |
| NFR-1 |  | The self-test finishes on a CPU-only machine. |

| AC | requirement | criterion |
|---|---|---|
| AC-1.1 | FR-1 | given a reference and one quantized checkpoint scored on one corpus, when the run completes, then the stored result for that checkpoint and corpus has a mean divergence, a top-1 agreement and a perplexity change, each with a lower and an upper bound |
| AC-1.2 | FR-1 | given a configuration that lists no quantized checkpoint, when the run is started, then the run is refused with an error before any model is loaded and no report is written |
| AC-2.1 | FR-2 | given a checkpoint whose mean-divergence interval has its lower bound at or below the upper bound of the noise floor, when the report is rendered, then its row is labelled within noise; otherwise above noise |
| AC-2.3 | FR-2 | given a run with two or more quantized checkpoints, when the report is rendered, then each checkpoint has its own row against the reference and the report contains no ranking, winner or pairwise comparison between checkpoints |
| AC-2.2 | FR-2 | given a measured noise floor for the reference scored twice under different batch composition, when the report is rendered, then every divergence row shows its multiple of that floor, or, when the multiple exceeds 10,000 (a floor near its 1e-7 resolution), the bound ">10,000x" |
| AC-3.1 | FR-3 | given a finished run, when its stored result is read, then every model and dataset has a revision hash, and the environment record names the software versions and the GPU model |
| AC-3.2 | FR-3 | given a stored run and its original configuration, when the report is regenerated from the stored files without a GPU, then the regenerated report has the same numbers as the original |
| AC-3.3 | FR-3 | given a finished run and its original configuration, when the run is repeated on the same pinned inputs and hardware, then after one repeat, each repeated mean divergence differs from the original by at most 1e-7 nats |
| AC-4.1 | FR-4 | given a finished run, when the report is rendered, then it states the context length, stride, token count and precision the run used |
| AC-5.1 | FR-5 | given several checkpoints scored in one run, when the report is rendered, then every checkpoint has a row with its numbers, in the same table |
| AC-5.2 | FR-5 | given a checkpoint whose result is within the noise floor, when the report is rendered, then that checkpoint keeps its row with its numbers, labelled within noise |
| AC-5.3 | FR-5 | given a run in which scoring of one checkpoint raises, when the run is executed, then the run fails, a failure note is written in place of the report, and the error is raised to the caller |
| AC-6.1 | FR-6 | given a clean checkout with no GPU and no network access, when the self-test command is run, then it scores a tiny model end to end, the scored numbers pass its checks, it prints a pass line (`smoke: ok`) and exits zero |
| AC-6.3 | FR-6 | given a self-test whose scored numbers fail a check (for example a quantized checkpoint identical to the reference), when the self-test command is run, then it raises a pipeline error, the command prints one error line and exits non-zero, and it prints no `smoke: ok` |
| AC-6.2 | FR-6 | given a clean checkout with no GPU, when the demo command is run, then a report and a layers.md file with per-layer views (per-layer error tables) are written and the command exits zero |

<!-- requirements:end -->
