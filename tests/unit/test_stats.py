import numpy as np
import pytest
import torch

from llm_quantization_quality_eval.core.stats import (
    delta_ppl,
    paired_diff_ci,
    quantiles,
    reject_identical_arms,
    times_floor,
)


def test_quantiles_match_torch_quantile() -> None:
    values = torch.randn(1001, generator=torch.Generator().manual_seed(0)).double()
    qs = [0.0, 0.5, 0.9, 0.99, 1.0]
    expected = torch.quantile(values, torch.tensor(qs, dtype=torch.double))
    assert quantiles(values, qs) == pytest.approx([float(v) for v in expected])


def test_quantiles_handle_more_than_torch_quantile_limit() -> None:
    assert quantiles(torch.zeros(2**24 + 1), [0.99]) == [0.0]


def test_quantiles_refuse_empty_and_out_of_range() -> None:
    with pytest.raises(ValueError, match="zero values"):
        _ = quantiles(torch.zeros(0), [0.5])
    with pytest.raises(ValueError, match="outside"):
        _ = quantiles(torch.zeros(3), [1.5])


def test_times_floor_and_delta_ppl() -> None:
    assert times_floor(-0.3, 0.1) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="positive"):
        _ = times_floor(0.3, 0.0)
    assert delta_ppl(0.0, 0.0) == 0.0
    assert delta_ppl(1.0, 0.0) > 0.0


def test_identical_arms_are_rejected_and_paired_ci_signs_the_difference() -> None:
    base = np.linspace(1.0, 2.0, 40)
    with pytest.raises(ValueError, match="identical"):
        reject_identical_arms(base, base.copy())
    reject_identical_arms(base + 0.1, base)
    ci = paired_diff_ci(base - 0.5, base, seed=0)
    assert ci.high < 0.0
    with pytest.raises(ValueError, match="same prompts"):
        _ = paired_diff_ci(base[:5], base, seed=0)
