"""bootstrap_mean_ci and the stats helpers: known answers, determinism, boundaries."""

import math
import warnings

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import (
    MIN_SUBSETS,
    MeanCi,
    TooFewSubsets,
    bootstrap_mean_ci,
)
from llm_quantization_quality_eval.core.stats import (
    delta_ppl,
    paired_diff_ci,
    quantiles,
    reject_identical_arms,
    times_floor,
)


def _values(n: int, seed: int = 0) -> NDArray[np.float64]:
    return np.random.default_rng(seed).normal(1.0, 0.3, n)


def test_ci_contains_the_estimate() -> None:
    ci = bootstrap_mean_ci(_values(60))
    assert ci.low <= ci.mean <= ci.high


def test_ci_mean_is_the_plain_mean_without_weights() -> None:
    values = _values(45)
    assert bootstrap_mean_ci(values).mean == pytest.approx(values.mean(), abs=1e-12)


def test_ci_mean_is_the_ratio_of_sums_with_weights() -> None:
    sums = np.arange(1.0, 41.0)
    weights = np.linspace(1.0, 4.0, 40)
    assert bootstrap_mean_ci(sums, weights).mean == pytest.approx(sums.sum() / weights.sum())


def test_ci_reports_the_subset_count() -> None:
    assert bootstrap_mean_ci(_values(37)).n_subsets == 37


def test_ci_is_deterministic_for_a_fixed_seed() -> None:
    values = _values(50)
    assert bootstrap_mean_ci(values, seed=3) == bootstrap_mean_ci(values, seed=3)


def test_ci_differs_across_seeds() -> None:
    values = _values(50)
    assert bootstrap_mean_ci(values, seed=1).low != bootstrap_mean_ci(values, seed=2).low


def test_ci_is_invariant_to_window_order() -> None:
    values = _values(50)
    shuffled = np.random.default_rng(9).permutation(values)
    a, b = bootstrap_mean_ci(values), bootstrap_mean_ci(shuffled)
    assert a.mean == pytest.approx(b.mean, abs=1e-12)
    # resample indices differ per order, so the bounds agree only to Monte-Carlo error
    assert a.low == pytest.approx(b.low, abs=0.05)
    assert a.high == pytest.approx(b.high, abs=0.05)


def test_ci_shrinks_with_more_windows() -> None:
    small = bootstrap_mean_ci(_values(30, seed=4))
    large = bootstrap_mean_ci(_values(600, seed=4))
    assert (large.high - large.low) < (small.high - small.low)


def test_ci_scales_with_the_data() -> None:
    values = _values(40)
    base, scaled = bootstrap_mean_ci(values), bootstrap_mean_ci(values * 10)
    assert scaled.low == pytest.approx(base.low * 10, rel=1e-6)
    assert scaled.high == pytest.approx(base.high * 10, rel=1e-6)


def test_ci_translates_with_the_data() -> None:
    values = _values(40)
    base, shifted = bootstrap_mean_ci(values), bootstrap_mean_ci(values + 5.0)
    assert shifted.low == pytest.approx(base.low + 5.0, abs=1e-6)


def test_ci_is_a_point_on_constant_data() -> None:
    ci = bootstrap_mean_ci(np.full(MIN_SUBSETS, 0.25))
    assert (ci.low, ci.mean, ci.high) == (0.25, 0.25, 0.25)


def test_ci_is_a_point_when_every_ratio_is_equal_despite_unequal_weights() -> None:
    weights = np.linspace(1.0, 3.0, MIN_SUBSETS)
    ci = bootstrap_mean_ci(weights * 0.5, weights)
    assert ci.low == ci.high == pytest.approx(0.5)


def test_ci_bounds_property_returns_low_and_high() -> None:
    assert MeanCi(1.0, 0.5, 1.5, 30).bounds == (0.5, 1.5)


@pytest.mark.parametrize("n", [0, 1, MIN_SUBSETS - 1])
def test_too_few_subsets_raise_with_the_count(n: int) -> None:
    with pytest.raises(TooFewSubsets, match=f"got {n}") as info:
        _ = bootstrap_mean_ci(np.ones(n))
    assert info.value.n_subsets == n


def test_too_few_subsets_is_a_value_error() -> None:
    assert issubclass(TooFewSubsets, ValueError)


def test_exactly_min_subsets_is_accepted() -> None:
    assert bootstrap_mean_ci(_values(MIN_SUBSETS)).n_subsets == MIN_SUBSETS


def test_ci_refuses_two_dimensional_input() -> None:
    with pytest.raises(ValueError, match="equal 1-D shapes"):
        _ = bootstrap_mean_ci(np.ones((30, 2)))


def test_ci_refuses_weight_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="equal 1-D shapes"):
        _ = bootstrap_mean_ci(np.ones(40), np.ones(39))


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_ci_refuses_non_positive_weights(bad: float) -> None:
    weights = np.ones(40)
    weights[7] = bad
    with pytest.raises(ValueError, match="weight must be positive"):
        _ = bootstrap_mean_ci(_values(40), weights)


def test_ci_refuses_nan_weights() -> None:
    weights = np.ones(40)
    weights[0] = math.nan
    with pytest.raises(ValueError, match="weight must be positive"):
        _ = bootstrap_mean_ci(_values(40), weights)


def test_quantiles_of_one_to_five_match_linear_interpolation() -> None:
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    assert quantiles(values, [0.0, 0.25, 0.5, 1.0]) == [1.0, 2.0, 3.0, 5.0]


def test_quantiles_interpolate_between_points() -> None:
    assert quantiles(torch.tensor([0.0, 10.0]), [0.3]) == pytest.approx([3.0])


def test_quantiles_flatten_multi_dimensional_input() -> None:
    assert quantiles(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), [0.5]) == [2.5]


def test_quantiles_of_a_single_value_is_that_value() -> None:
    assert quantiles(torch.tensor([7.0]), [0.0, 0.99]) == [7.0, 7.0]


def test_quantiles_refuse_empty_input() -> None:
    with pytest.raises(ValueError, match="zero values"):
        _ = quantiles(torch.empty(0), [0.5])


@pytest.mark.parametrize("q", [-0.01, 1.01, math.inf])
def test_quantiles_refuse_out_of_range_q(q: float) -> None:
    with pytest.raises(ValueError, match="outside"):
        _ = quantiles(torch.ones(3), [q])


def test_quantiles_refuse_nan_q() -> None:
    with pytest.raises(ValueError, match="outside"):
        _ = quantiles(torch.ones(3), [math.nan])


def test_quantiles_with_no_qs_is_empty() -> None:
    assert quantiles(torch.ones(3), []) == []


def test_paired_diff_ci_is_arm_minus_base() -> None:
    base = _values(40, seed=1)
    arm = base + 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci = paired_diff_ci(arm, base, seed=0)
    assert ci.mean == pytest.approx(0.1, abs=1e-12)


def test_paired_diff_ci_of_a_constant_shift_has_finite_bounds() -> None:
    base = _values(40, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci = paired_diff_ci(base + 0.1, base, seed=0)
    assert math.isfinite(ci.low)
    assert math.isfinite(ci.high)


def test_paired_diff_ci_sign_negative_when_arm_is_closer() -> None:
    base = _values(40, seed=1)
    arm = base - np.abs(_values(40, seed=2)) - 0.1
    assert paired_diff_ci(arm, base, seed=0).high < 0.0


def test_paired_diff_ci_refuses_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="same prompts"):
        _ = paired_diff_ci(np.ones(40), np.ones(41), seed=0)


def test_paired_diff_ci_needs_enough_prompts() -> None:
    with pytest.raises(TooFewSubsets):
        _ = paired_diff_ci(np.ones(5), np.zeros(5), seed=0)


@pytest.mark.parametrize(
    ("delta", "floor", "expected"), [(0.5, 0.25, 2.0), (-0.5, 0.25, 2.0), (0.0, 1.0, 0.0)]
)
def test_times_floor_is_absolute_ratio(delta: float, floor: float, expected: float) -> None:
    assert times_floor(delta, floor) == expected


@pytest.mark.parametrize("floor", [0.0, -1e-9, -3.0])
def test_times_floor_refuses_non_positive_floor(floor: float) -> None:
    with pytest.raises(ValueError, match="noise floor must be positive"):
        _ = times_floor(1.0, floor)


def test_delta_ppl_is_zero_for_equal_nll() -> None:
    assert delta_ppl(2.0, 2.0) == 0.0


def test_delta_ppl_matches_exp_difference() -> None:
    assert delta_ppl(math.log(12.0), math.log(10.0)) == pytest.approx(2.0, abs=1e-12)


def test_delta_ppl_is_negative_when_the_arm_is_better() -> None:
    assert delta_ppl(1.0, 2.0) < 0.0


def test_delta_ppl_overflows_to_an_error_for_huge_nll() -> None:
    with pytest.raises(OverflowError):
        _ = delta_ppl(1e4, 0.0)


def test_reject_identical_arms_raises_on_bit_identical_scores() -> None:
    scores = _values(10)
    with pytest.raises(ValueError, match="never quantized"):
        reject_identical_arms(scores, scores.copy())


def test_reject_identical_arms_passes_on_a_tiny_difference() -> None:
    scores = _values(10)
    reject_identical_arms(scores + 1e-12, scores)


def test_reject_identical_arms_ignores_shape_mismatch() -> None:
    reject_identical_arms(np.ones(3), np.ones(4))


def test_noise_floor_ratio_of_kl_0_0086_over_floor_0_00105_is_8_19x() -> None:
    assert times_floor(0.0086, 0.00105) == pytest.approx(8.1904762, abs=1e-6)


@pytest.mark.parametrize("c", [0.0, 0.0086, 3.5])
def test_bca_ci_of_a_constant_sample_is_exactly_the_constant(c: float) -> None:
    ci = bootstrap_mean_ci(np.full(40, c))
    assert (ci.low, ci.high) == (c, c)
