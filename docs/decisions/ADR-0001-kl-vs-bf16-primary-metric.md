# ADR-0001: KL divergence against the BF16 reference as the primary metric

## Context and problem statement
A quantized model should be judged by how far its output distribution moves from the model it was made from (PRD-002). Forces:

- Perplexity can match while the distribution has shifted (PRD-002), so a scalar likelihood hides change that matters. This is the force that separates KL from perplexity change: KL compares the full top-k distribution at each position, while perplexity change reduces each position to the log-likelihood of one observed token, so a flattening that leaves the mean log-likelihood unchanged moves KL but not perplexity (within the top-k; flattening inside the tail bucket is invisible to both, see Negative). If this force vanished (the use case is one fixed task), the flip condition in the next paragraph applies.
- Task accuracy depends on a benchmark's prompt format and item count, and hides shifts that do not change the top answer. No measurement of its noise is cited here.
- The tool must score many quants of one reference from one cached teacher pass, with an interval (PRD-002) and a noise floor (ADR-0002).


## Considered options
- **Task accuracy** -- measures what users see; wins when the use case is one fixed task with enough test items.
- **Perplexity change** -- cheap and needs no reference; wins when no BF16 reference can be run.
- **KL divergence against the BF16 reference** -- compares the teacher's top-k distribution plus one tail bucket at every position (`core/scoring/divergence.py`, `TAIL_FLOOR`), so it is sensitive to distribution shape that a scalar likelihood is not; wins when the aim is to compare quantization methods of one reference.
- **Top-1 agreement alone** -- already computed; ignores probability mass, so a quant that keeps the argmax but flattens the distribution scores perfectly. Kept as a supporting figure; wins only when the sole question is whether the top answer changes.
- **Reverse KL or Jensen-Shannon** -- reverse KL is student-weighted, Jensen-Shannon is symmetric; neither is implemented. The direction is teacher-to-student, which penalises a quant that loses mass the reference had. Jensen-Shannon wins when symmetry between reference and quant is required; reverse KL wins when mass the quant assigns and the reference did not is the quantity of interest.
- **Full-vocabulary KL** -- exact, but the cache would hold the full vocabulary per position. Shipped as the opt-in `kl_method = "full"` (ADR-0004); the top-k cache stays the default as the cost trade-off. Separately, the top-k KL is checked against the exact KL on a full-vocabulary cache (`tests/property/test_kl_properties.py`).
- **LLM judge or pairwise preference** -- measures what users see, needs a judge model and is itself noisy; out of scope for an eval-only tool.

The choice rests on the argument in Context, not on a sensitivity study.

## Decision
We will use KL divergence of each quant against the BF16 reference as the primary metric, with top-1 agreement and perplexity change as supporting figures. The decision is provisional (no sensitivity study, see Considered options), although the sidecar is `accepted` and `type-1` because reversing costs a re-run. "Primary" means the headline mean-KL column in the report and the value the ADR-0002 label is applied to (the label compares a quant's KL against the noise floor). This bundles four choices, each stated so it can be revisited; choices 1 and 2 are coupled (the direction defines the metric), and a change to any single choice is made by a new ADR that amends this one and names the item number:

1. KL as primary metric (argued above).
2. Direction: teacher (BF16) to student (quant).
3. Amended by ADR-0004: top-k stays the default and full-vocabulary KL is the opt-in (`kl_method = "full"`). Top-k plus one tail bucket (`kl_method = "topk"`, `top_k = 128` in every config; `TAIL_FLOOR = 1e-6`, a floor of 1e-12 turned float32 rounding of the cached top-k sum into about 3e-6 of spurious KL, per the comment at `divergence.py-34`).
4. Aggregation: per-window means, with a seeded BCa bootstrap over windows (per-window KL is not assumed Gaussian; BCa corrects bias and skew, and the seed is passed to the resampling generator, `np.random.default_rng(seed)` at `bootstrap_ci.py`, so the interval is reproducible; the seed is `protocol.seed`, default 0, and every config sets 0). The bootstrap refuses fewer than 30 windows (`MIN_SUBSETS`, `core/scoring/bootstrap_ci.py`, `TooFewSubsets`); with non-overlapping windows (`stride = ctx`) at `ctx = 2048` that is at least 61,440 tokens, and overlapping windows need fewer tokens for the same count. Every config uses `stride = ctx`. The model configs in `configs/` use `ctx = 2048` and `tokens = 65536` (32 windows); `configs/demo-cpu.toml` uses `ctx = 128`, `tokens = 4096` (also 32 windows).

Per-token sensitivity relative to accuracy or perplexity is not measured. Perplexity change here is also a per-window mean over every position, so "uses every position" does not separate it from KL.

## Consequences
**Positive:**
- Intervals are over many windows of one corpus (at least 30 windows); whether they are tighter than perplexity-change intervals is not measured.
- The score does not depend on a benchmark's prompt format.

**Negative:**
- A low KL does not prove a quant is better for a given task.
- A BF16 teacher pass must be built once per corpus and model; the cache is gated by its identity fields (DS-002). Quants are scored against the cached top-k teacher, so BF16 does not run beside each quant. Only the A/A floor re-scores BF16 (ADR-0002).
- The metric is only as good as the top-k truncation; the tail shape is discarded.
- KL magnitudes compare quants of one reference only, not across models or tokenizers.
- Windows overlap when `stride` is below `ctx` (`core/schema.py` only forbids stride above ctx), so per-window KL values are not independent and the bootstrap interval is narrower than independent windows would give (DS-002 Sec 3).
- A quant identical to the reference is refused only after it has been scored (`app/score_quant.py`), so a full scoring pass is spent before the refusal.
- The sidecar says type-1 because reversing is costly: the stored teacher cache format (`top_k`, `core/schema.py`), the results schema (`RESULTS_SCHEMA_VERSION`) and the stored runs under `results/` all carry KL. Reversal means rebuilding the BF16 teacher pass per corpus and model, re-scoring every quant, bumping the results schema and re-issuing the stored numbers, which are not comparable across metrics. The code change is small; the re-run and re-issue cost is the one-way part.

**Neutral:**
- Perplexity change is still reported next to it.

## Confirmation
Named tests that fail if the KL implementation or the 30-window floor changes (they do not guard the choice of KL as headline):

- `tests/property/test_kl_properties.py` -- top-k KL is non-negative, zero against itself, and matches exact KL on a full-vocabulary cache.
- `tests/unit/test_bootstrap_ci.py::test_raises_below_min_subsets` -- the 30-window floor.

The flip condition has no numeric threshold ("enough test items"), so it is a judgement call, not a testable trigger. Run: `nice -n 19 make check` (runs at G4).
