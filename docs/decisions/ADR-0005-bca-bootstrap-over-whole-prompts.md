# ADR-0005: BCa bootstrap that resamples whole prompts and refuses fewer than 30

## Context and problem statement
Every headline number is a mean over many tokens with a 95% interval. Tokens inside one prompt are not independent, so a token-level bootstrap gives intervals that are too narrow, and a narrow interval makes a "within noise" label (ADR-0002) too easy to lose. With few resampling units, any percentile interval is unreliable.

## Considered options
- A. Percentile bootstrap over tokens: the simplest and cheapest; it treats tokens of one prompt as independent, so the interval is expected to be too narrow (this was not measured on the repo's data).
- B. Normal-theory interval on the mean: needs no resampling and is the cheapest; it assumes a symmetric distribution, and per-prompt KL is expected to be right-skewed (not measured on the repo's data).
- C. BCa bootstrap over whole prompts, refusing too few prompts (chosen).

## Decision
We will use option C in `core/scoring/bootstrap_ci.py`. `bootstrap_mean_ci(sums, weights, seed)` resamples whole subsets (a prompt or window) as units with `scipy.stats.bootstrap`, `method="BCa"`, 10 000 resamples, 95% confidence. `sums[i]` is subset i's total and `weights[i]` its size, so the point estimate is the token-weighted ratio `sum(sums) / sum(weights)`. Weights default to 1 for paired per-prompt differences.

- Fewer than `MIN_SUBSETS = 30` subsets raises `TooFewSubsets`; there is no fallback interval.
- Non-finite sums or weights and non-positive weights raise `ValueError`.
- Constant data (spread within 1e-12 relative) returns a zero-width interval at the mean, because BCa is undefined there.
- The seed is fixed per call (`np.random.default_rng(seed)`), so one input gives one interval. Callers pass `config.protocol.seed` (`core/schema.py`, the recipe's protocol), so the same recipe gives the same interval. Whether the seed is also written into each result file is not checked here.

## Consequences
- A run needs at least 30 windows; the smoke check sizes itself to 32 windows for that reason (`app/smoke.py`, `SMOKE_CTX = 64`, `SMOKE_TOKENS = 2048`).
- Intervals are reproducible and honest about skew; the cost is 10 000 resamples per interval.
- A run with too little data fails loudly instead of printing a number that looks precise.

## Reversibility and revisit condition
- Reversible: the interval method lives in `core/scoring/bootstrap_ci.py`; the stored per-window scores do not depend on it, so a different interval method is a re-computation from stored windows, not a re-score.
- Revisit if a run must work with fewer than 30 windows, or if the intervals are shown to under-cover on the repo's own repeat runs.

## Confirmation
- `tests/unit/test_bootstrap_ci.py` -- the 30-subset refusal, the weighted mean, seed determinism, the constant-data case, bad weights.
- `tests/property/test_core_properties.py` -- the interval contains the estimate, is deterministic per seed, is permutation invariant, narrows with ten times the windows.
Run: `nice -n 19 make check`.
