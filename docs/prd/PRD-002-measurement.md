# Measurement of quality loss (PRD-002)
## Problem in context
A quantized model is judged by how far its output distribution moves from the BF16 reference. Perplexity can match while the distribution has shifted, and any single number varies slightly with batch composition and kernel choice (two reruns with the same batch on the same hardware agree; see Noise floor). Without a measured floor for that variation a small divergence cannot be read. The measurement therefore pairs each divergence with an interval over text windows and a floor from the reference scored against itself. The FR, AC, NFR and SM fields are in `PRD-002-measurement.spec.yaml`. The umbrella is PRD-001; reporting is PRD-004.
## Evidence
Key terms:
- Window: one fixed-length span of tokens (`ctx`, advanced by `stride`; both protocol settings of the run configuration) from the scored text; the unit that is resampled. Overlapping windows (stride below ctx) are treated as independent and the run says so.
- Divergence: KL divergence of the quant's next-token distribution (over the vocabulary, given the preceding tokens) from the reference's, averaged over positions in a window; the per-token divergence is the same quantity at one position before averaging. Probability mass outside the stored top-k (`protocol.top_k`) is treated as one tail bucket whose mass is the larger of the actual tail and 1e-6; a reference tail not above 1e-6 counts as no tail so float32 rounding in the tail cannot show up as divergence.
- Top-1 agreement: share of positions where the reference's most likely token is also a most likely token of the quant (tie-aware, because BF16 logits tie often; `test_top1_counts_a_tied_maximum_as_agreement`).
- Noise floor: mean divergence between the reference's cached log-probabilities (batch size 1) and a second scoring of the same reference, weights and tokens at a larger batch size (2, `AA_BATCH_SIZE`; the A/A pair); the two differ by kernel choice and floating-point accumulation order under the changed batch, so it is a batch-composition floor, not the spread of two reruns. The floor has its own bootstrap interval over windows (the same Interval). The floor is reported as measured; only the divisor of the floor multiple is raised to 1e-7 nats (the float32 resolution), so the multiple is always defined.
- Interval: a 95 % bias-corrected accelerated bootstrap interval (BCa) over windows, 10,000 resamples, fixed seed (`protocol.seed`, default 0). It is carried by mean divergence, top-1 agreement and perplexity change and by the noise floor.
- Floor multiple: a quant's mean divergence (the mean of the per-window divergences over all windows) divided by the noise floor's mean, the divisor raised to 1e-7 nats when below it.
- Within noise (the label of FR-4): the lower bound of the quant's divergence interval is at or below the upper bound of the noise floor's interval, so touching or straddling the floor counts; this includes a quant below the floor, so it means "no damage detectable", not "damage present". Any other result reads "above noise".
## Alternatives
Reporting a single point value per quant, as most public comparisons do, is not done: it cannot separate a real loss from variation. Non-goal: any table without an interval and a floor.

<!-- requirements:start (generated from the spec file) -->

## Requirements at a glance

| id | priority | requirement |
|---|---|---|
| FR-1 | MUST | For each quant and corpus the run measures mean divergence from the reference, top-1 agreement with the reference and perplexity change, each over the same text windows as the reference. A quant whose scores are bit-identical to the reference on every window is refused instead of scored. (Goal 2 - Damage that perplexity hides) |
| FR-2 | MUST | Each of the three means of FR-1 (divergence, top-1 agreement, perplexity change), and the noise floor each carry a 95 % bias-corrected accelerated bootstrap interval resampled over text windows, 10,000 resamples, fixed seed (default 0). (Goal 1 - Honest difference) |
| FR-3 | MUST | The run measures a noise floor, with its own interval over windows, by scoring the reference against itself at batch size 1 and at a larger batch size (2, AA_BATCH_SIZE), and states each quant's divergence as a multiple of the floor's mean. (Goal 1 - Honest difference) |
| FR-4 | MUST | A quant whose divergence interval has its lower bound at or below the upper bound of the noise floor's interval is labelled 'within noise'; any other quant is labelled 'above noise'. The label uses these intervals only. (Goal 1 - Honest difference) |
| FR-5 | MUST | Every quant is measured against the reference only. The run computes no paired difference, p-value, verdict or ranking between quants; each quant's numbers stand on their own. (Goal 1 - Honest numbers) |
| FR-6 | MUST | A run with the same pinned revisions, settings and seed produces the same measured values on rerun on the same machine and software versions; across hardware or kernels the values may differ by the noise floor's order, and the repository does not assert more. (Goal 3 - Reproducible) |
| FR-7 | MUST | A model or text revision given as anything but a full 40-character commit hash is refused before any model is loaded. (Goal 3 - Reproducible) |
| FR-8 | MUST | A reference result stored for earlier use is reused only when model, text, window settings and precision (the dtype) all match. A changed identity is a miss and is recomputed. A stored result whose contents contradict its key is refused: the run fails with an error. (Goal 3 - Reproducible) |
| FR-9 | MUST | Results whose divergence is within the noise floor stay in the stored results with their numbers. (Goal 5 - Misses kept) |
| FR-10 | SHOULD | Each result records the calibration text name of its quant, and the result carries a `calibration_overlap` field listing each scored corpus whose name equals that calibration set (the flag; no warning or failure is raised). (Goal 4 - Limits first) |
| FR-11 | MUST | A scoring pass that produces a non-finite divergence, top-1 or perplexity value for any window fails the run with an error naming the metric, the first affected window indices and the count of affected windows, and stores no result for it. (Goal 4 - Limits first) |
| FR-12 | SHOULD | Besides the mean, each result records the median, 99th percentile, 99.9th percentile and maximum of the per-token divergence (the KL at one token position, before averaging over a window), so rare large errors stay visible. (Goal 2 - Damage that perplexity hides) |
| NFR-1 |  | Interval estimates are stable: two resamplings of the same values with different seeds (a test-only comparison; a run always uses its one fixed seed) agree on interval width. |

| AC | requirement | criterion |
|---|---|---|
| AC-1.1 | FR-1 | given a reference and a quant that return identical outputs on every window, when the quant is scored, then the run refuses the quant as identical to the reference instead of reporting a score |
| AC-1.2 | FR-1 | given a quant whose outputs differ from the reference on some windows, when the quant is scored, then mean divergence is greater than 0 and top-1 agreement is less than 1 |
| AC-1.3 | FR-1 | given a corpus with fewer than 30 windows, when scoring starts, then the configuration is refused before any model is loaded and no result is stored |
| AC-2.1 | FR-2 | given per-window divergences with a non-zero spread, when the interval is computed, then lower < mean < upper |
| AC-2.2 | FR-2 | given per-window divergences that are all equal, when the interval is computed, then lower == mean == upper |
| AC-3.1 | FR-3 | given a completed run, when the results are read, then a noise floor value greater than or equal to 0 is present and every quant states a floor multiple |
| AC-3.2 | FR-3 | given a noise floor of 0, when a floor multiple is computed, then the divisor of the floor multiple is raised to a fixed resolution of 1e-7 nats, so the multiple is always defined and no division error is raised; the stored floor keeps its measured value |
| AC-4.1 | FR-4 | given a quant whose divergence interval lies wholly at or below the upper bound of the noise floor's interval, when the result is labelled, then the label reads within noise |
| AC-4.2 | FR-4 | given a quant whose divergence interval has its lower bound above the upper bound of the noise floor's interval, when the result is labelled, then the label reads above noise |
| AC-4.3 | FR-4 | given a quant whose divergence interval has its lower bound at or below the upper bound of the noise floor's interval and its upper bound above it, when the result is labelled, then the label reads within noise |
| AC-5.1 | FR-5 | given three quants and one corpus, when the run completes, then the results hold one score per quant, measured against the reference, and no field that relates one quant to another |
| AC-6.1 | FR-6 | given two runs on the same hardware with the same pinned revisions, settings and seed, when their results are compared, then the resampling step returns identical interval bounds for the same values and seed |
| AC-7.1 | FR-7 | given a revision given as a branch name or a 7-character prefix instead of a full 40-character commit hash, when the run starts, then the run is refused with an error naming the revision and no model is loaded |
| AC-8.1 | FR-8 | given a stored reference result whose text (token ids) differs from the current run; model, window-setting and dtype mismatches are not separately tested, when the run starts, then the reference is recomputed under a different key and the stored one is not used |
| AC-8.2 | FR-8 | given a stored reference result whose model, text, window settings and precision all match, when the run starts, then the stored shard is reused unchanged and not rebuilt; the noise-floor rescoring pass of FR-3 is separate and is still performed |
| AC-8.3 | FR-8 | given a stored shard that was written under a different key, when the run starts, then the run fails with a cache-mismatch error |
| AC-9.1 | FR-9 | given a quant measured against the reference whose difference from the reference is zero, negative, or positive with an interval that spans 0 (a null or inconclusive result), when results are stored, then the difference and its interval are present in the stored results. The pair is always quant and reference, never two quants (FR-5). |
| AC-10.1 | FR-10 | given a quant whose calibration set name equals a scored corpus name, when its result is stored, then the stored result lists that corpus in its `calibration_overlap` field (no warning or failure is raised) |
| AC-11.1 | FR-11 | given a scoring pass where one window's divergence is NaN, when the pass finishes, then the run fails with an error naming the metric, the first window indices and the count, and no result is stored |
| AC-12.1 | FR-12 | given a scored quant, when its result is stored, then the stored corpus score holds median, 99th percentile, 99.9th percentile and maximum per-token divergence |

<!-- requirements:end -->
