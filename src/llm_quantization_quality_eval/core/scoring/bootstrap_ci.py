"""BootstrapCI: the 95% interval of a mean over K disjoint eval subsets.

Tokens inside one prompt are not iid, so the resampling unit is the subset (a prompt), never the
token. The interval is BCa; below MIN_SUBSETS subsets it is not trustworthy, so it raises instead.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import bootstrap

__all__ = ["CONFIDENCE", "MIN_SUBSETS", "RESAMPLES", "MeanCi", "TooFewSubsets", "bootstrap_mean_ci"]

MIN_SUBSETS = 30
CONFIDENCE = 0.95
RESAMPLES = 10_000
_CONSTANT_SPREAD = 1e-12  # relative to max(1, |value|): below this the data counts as constant


class TooFewSubsets(ValueError):
    def __init__(self, n_subsets: int) -> None:
        super().__init__(f"bootstrap CI needs >= {MIN_SUBSETS} disjoint subsets, got {n_subsets}")
        self.n_subsets: int = n_subsets


@dataclass(frozen=True)
class MeanCi:
    mean: float
    low: float
    high: float
    n_subsets: int

    @property
    def bounds(self) -> tuple[float, float]:
        return self.low, self.high


def _ratio_of_sums(
    sums: NDArray[np.float64], weights: NDArray[np.float64], axis: int
) -> NDArray[np.float64]:
    return sums.sum(axis=axis) / weights.sum(axis=axis)


def bootstrap_mean_ci(
    sums: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
    seed: int = 0,
) -> MeanCi:
    """sum(sums) / sum(weights) with its BCa CI, resampling subsets as whole units.

    `sums[i]` is subset i's total (KL summed over a prompt's tokens) and `weights[i]` its size, which
    gives the token-weighted mean. None weighs every subset 1: the plain mean of per-subset values,
    e.g. paired per-prompt differences. One seed resamples the same subsets in every call.
    """
    if weights is None:
        weights = np.ones_like(sums)
    if sums.ndim != 1 or sums.shape != weights.shape:
        raise ValueError(f"sums {sums.shape} and weights {weights.shape} must be equal 1-D shapes")
    if sums.size < MIN_SUBSETS:
        raise TooFewSubsets(sums.size)
    if not (np.all(np.isfinite(sums)) and np.all(np.isfinite(weights))):
        raise ValueError("subset sums and weights must be finite (NaN or inf in the scores)")
    if not np.all(weights > 0):
        raise ValueError("every subset weight must be positive")
    mean = float(sums.sum() / weights.sum())
    ratios = sums / weights
    # BCa is undefined on constant data; float noise (base + 0.1 - base) counts as constant
    if np.ptp(ratios) <= _CONSTANT_SPREAD * max(1.0, float(np.linalg.norm(ratios, ord=np.inf))):
        return MeanCi(mean, mean, mean, sums.size)
    result = bootstrap(
        (sums, weights),
        _ratio_of_sums,
        paired=True,
        vectorized=True,
        n_resamples=RESAMPLES,
        confidence_level=CONFIDENCE,
        method="BCa",
        rng=np.random.default_rng(seed),
    )
    interval = result.confidence_interval
    return MeanCi(mean, float(interval.low), float(interval.high), sums.size)
