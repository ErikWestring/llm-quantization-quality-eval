import numpy as np
import pytest

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import (
    MIN_SUBSETS,
    TooFewSubsets,
    bootstrap_mean_ci,
)


def test_raises_below_min_subsets() -> None:
    with pytest.raises(TooFewSubsets) as err:
        _ = bootstrap_mean_ci(np.ones(MIN_SUBSETS - 1))
    assert err.value.n_subsets == MIN_SUBSETS - 1


def test_weighted_mean_is_ratio_of_sums_and_covered() -> None:
    rng = np.random.default_rng(1)
    counts = rng.integers(100, 600, MIN_SUBSETS).astype(np.float64)
    sums = counts * rng.normal(0.2, 0.05, MIN_SUBSETS)
    ci = bootstrap_mean_ci(sums, counts, seed=0)
    assert ci.mean == pytest.approx(sums.sum() / counts.sum())
    assert ci.low < ci.mean < ci.high
    assert ci.n_subsets == MIN_SUBSETS


def test_unweighted_is_plain_mean_and_seed_is_deterministic() -> None:
    values = np.random.default_rng(2).normal(0.0, 1.0, 40)
    first, second = bootstrap_mean_ci(values, seed=7), bootstrap_mean_ci(values, seed=7)
    assert first == second
    assert first.mean == pytest.approx(values.mean())


def test_constant_values_give_point_interval() -> None:
    ci = bootstrap_mean_ci(np.zeros(MIN_SUBSETS))
    assert ci.bounds == (0.0, 0.0)


@pytest.mark.parametrize(
    ("sums", "weights"),
    [
        (np.ones(MIN_SUBSETS), np.ones(MIN_SUBSETS + 1)),
        (np.ones(MIN_SUBSETS), np.zeros(MIN_SUBSETS)),
    ],
)
def test_rejects_bad_weights(sums: np.ndarray, weights: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"shapes|positive"):
        _ = bootstrap_mean_ci(sums, weights)
