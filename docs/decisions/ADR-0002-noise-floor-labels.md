# ADR-0002: Within-noise labels from an A/A noise floor

## Context and problem statement
The same BF16 weights give slightly different logits at different batch sizes, so a measured KL is never exactly zero even for an identical model. A difference smaller than that wobble is not distinguishable from kernel noise. Two forces drive the decision: the wobble depends on hardware and library versions, so a fixed constant would not follow it; and a cheap measurement exists (one extra reference pass per corpus). Flip conditions: if kernels were bit-deterministic across batch sizes, the measured floor would be 0 and its divisor would sit at the resolution clamp (see Consequences) and the extra pass would buy nothing; if the hardware and kernels never changed, a fixed constant would do; if the proxy below is shown not to hold (quants scored at other batch sizes, or a quantized kernel path noisier than the BF16 one), the floor measures the wrong thing and this ADR is re-decided.

The floor is a proxy: it is the spread of the reference scored at two batch sizes, while every quant is scored at one batch size (1, the default of `batch_size` in `app/score_quant.py`) against the cached teacher. Two batch compositions change the kernels used, so the spread stands in for kernel noise inside a quant-vs-reference KL. The proxy assumes the kernel noise a quant meets at its scoring batch size is of the same kind and size as the reference's batch-1-versus-batch-2 spread. It stops being right if quants were scored at other batch sizes, if a quantized kernel path is noisier than the BF16 one, or if noise came from sources other than batch composition; none of these is measured here. The A/A batch is built by repeating one window across the batch rows (`forward_logprobs` in `adapters/hf_model.py`), so it probes kernel selection by batch size, not interaction between different sequences in a batch.

## Considered options
- **No floor** -- simplest; wins only when every difference is far above kernel noise.
- **A fixed constant** -- cheap; wins when the hardware and kernels never change.
- **A measured A/A floor** -- the reference scored at two batch sizes on the same tokens; wins when the noise depends on hardware and must be measured per run.
- **Several batch-size pairs, taking the largest spread** -- covers more kernel paths and understates noise less; costs another reference pass per pair; wins when a single pair is shown to understate noise (for example, a quant-versus-reference spread on a known-identical model above the measured floor). Not shipped: one pair keeps the cost to one extra pass, at the risk of understating noise. That risk is not bounded here: if both batch sizes happen to use the same kernel path the spread is 0, and the floor interval collapses to 0, so a run with a zero floor means "no measured wobble on this pair", not proof of none.

## Decision
We will measure an A/A floor in every run: the reference scored at one batch size against the same reference at another (batch size 1, the cache, against `AA_BATCH_SIZE = 2`; DS-002 C-4). Both intervals are BCa bootstrap intervals over windows (a window is one `ctx`-token slice of the corpus, ADR-0001) of the per-window mean KL, i.e. the mean over the window's positions of the KL between the two scorings' distributions: the floor interval is that of the A/A pair, the quant interval that of the quant against the cached teacher. The label is an interval rule, not a multiple threshold: a quant is labelled "within noise" when the upper end of the floor interval is at or above the lower end of the quant's mean-KL interval (`_noise_label` in `adapters/report.py`, `score.mean_kl.low <= floor.high`; PRD-002 AC-4.1, AC-4.3). Overlap is the rule because a quant is called "above noise" only when its interval separates from the floor's; requiring the quant's whole interval to sit inside the floor's would label "above noise" every quant whose interval is not narrower than the floor's and centred inside it, even one whose mean KL equals the floor's, and claim more than the evidence supports. Each quant's KL is also reported as a multiple of the floor (mean KL divided by the floor mean, clamped below); the multiple is reporting-only and does not drive the label. The floor is a proxy (see Context), not a direct measurement of a quant's noise. Its batch-2 arm is re-scored in every run on that run's hardware and library versions, while its batch-1 arm is the cached teacher (see Negative); it is one A/A batch pair, summarised as a BCa bootstrap interval over windows with the run's seed (`app/run_eval.py-225`), not a single number. The label is a rendering property derived from the stored intervals; it is not stored in `results.json`. The floor mechanism and the label rule are coupled here: a change to either is revisited together with the other, and is made by a new ADR that amends this one.

Reversibility: the sidecar says type-2. Reversing to a fixed constant or no floor is a code change (the gate, the multiple and the extra pass) plus a results-schema bump for the stored `floors`; no cache rebuild and no re-scoring of quants is needed. The label is derived at render time, so stored runs keep their intervals; a report already published keeps its old label until it is re-rendered, and no tracked item covers re-issuing them.

## Consequences
**Positive:**
- A quant within the floor is labelled "within noise", i.e. not distinguishable from the reference.
- The floor is measured again in each run, so it follows the GPU and library versions used.

**Negative:**
- One extra reference pass per corpus, on top of the cache build and the batch-1 scoring.
- Understating risk: if batch sizes 1 and 2 share a kernel path the floor collapses to 0 and every quant above the resolution clamp reads "above noise"; a quant above true noise but below a measured floor is labelled "within noise". The same follows if a quantized kernel path is noisier than the BF16 one: the floor is then too low and a quant is called "above noise" on noise alone. A zero floor raises no warning or error and the report shows only the floor interval.
- The batch-1 arm of the A/A pair comes from the cached teacher, and the cache identity fields (`core/schema.py`) hold no hardware field. A cache reused across hardware makes the floor measure a hardware delta as well as kernel noise, and no check detects this.
- The divisor of the multiple is clamped at `FLOOR_RESOLUTION_NATS = 1e-7` nats (`app/run_eval.py`; DS-002 DSN-2) so the multiple stays defined; the stored floor interval and the gate use the unclamped floor. Multiples near the clamp measure the resolution, not noise.

## Confirmation
Named tests that fail if the decision changes:

- `tests/unit/test_run_eval.py::test_noise_floor_rescores_the_reference_at_a_second_batch_size` -- PRD-002 AC-3.1: the reference is forwarded at `AA_BATCH_SIZE`, the count of those passes matches the batch-1 passes, and the caveat names batch sizes 1 and 2.
- `tests/integration/test_report.py::test_rows_say_whether_they_are_within_the_noise_floor` -- the label rule through the report render path (`_noise_label`): the test helper gives every interval a +-10 % width, so with a floor of mean 0.001 (high 0.0011), quants at KL 0.05 and 0.01 are both "above noise" and none is "within noise".
- `tests/integration/test_report.py::test_a_row_inside_the_floor_is_labelled_within_noise` -- the other side: KL 0.0005 (low 0.00045) is "within noise".

The bootstrap interval itself is covered by `tests/unit/test_bootstrap_ci.py`, not by these two.

Run: `nice -n 19 make check`, the full gate, which includes the whole test suite and so both named tests (runs at G4).
