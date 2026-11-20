"""Numeric parity: the transferred maths gives the source's numbers on the same fixtures.

fixtures.json was produced by running the original implementation of these functions
on fixed inputs; only those numbers live here.
"""

import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import bootstrap_mean_ci
from llm_quantization_quality_eval.core.scoring.divergence import topk_kl, topk_of
from llm_quantization_quality_eval.core.stats import paired_diff_ci, quantiles

_Cases = list[dict[str, object]]
_FIXTURES = cast(
    dict[str, _Cases], json.loads((Path(__file__).parent / "fixtures.json").read_text("utf-8"))
)
_KL_ATOL = 1e-5  # the 1e-5 floor: float32 log-probs
_CI_ATOL = 1e-9  # same algorithm, same seed: only float noise may differ


def _tensor(values: object) -> torch.Tensor:
    return torch.tensor(cast(list[list[float]], values), dtype=torch.float32)


def _floats(values: object) -> np.ndarray:
    return np.array(cast(list[float], values), dtype=np.float64)


@pytest.mark.parametrize("case", _FIXTURES["topk_kl"])
def test_topk_kl_matches_the_source(case: dict[str, object]) -> None:
    cached = topk_of(_tensor(case["teacher_logprobs"]), cast(int, case["top_k"]))
    kl, agree = topk_kl(cached, _tensor(case["student_logprobs"]))
    np.testing.assert_allclose(kl.numpy(), _floats(case["kl"]), atol=_KL_ATOL)
    assert agree.tolist() == case["agree"]


@pytest.mark.parametrize("case", _FIXTURES["bootstrap_mean_ci"])
def test_bootstrap_mean_ci_matches_the_source(case: dict[str, object]) -> None:
    weights = None if case["weights"] is None else _floats(case["weights"])
    ci = bootstrap_mean_ci(
        _floats(case["sums"]),
        weights,
        seed=cast(int, case["seed"]),
    )
    assert ci.n_subsets == case["n_subsets"]
    assert (ci.mean, ci.low, ci.high) == pytest.approx(
        (case["mean"], case["low"], case["high"]), abs=_CI_ATOL
    )


@pytest.mark.parametrize("case", _FIXTURES["paired_diff_ci"])
def test_paired_diff_ci_matches_the_source(case: dict[str, object]) -> None:
    ci = paired_diff_ci(_floats(case["arm"]), _floats(case["base"]), seed=cast(int, case["seed"]))
    assert (ci.mean, ci.low, ci.high) == pytest.approx(
        (case["mean"], case["low"], case["high"]), abs=_CI_ATOL
    )


@pytest.mark.parametrize("case", _FIXTURES["quantiles"])
def test_quantiles_match_the_source(case: dict[str, object]) -> None:
    values = torch.tensor(cast(list[float], case["values"]), dtype=torch.float64)
    found = quantiles(values, cast(list[float], case["qs"]))
    assert found == pytest.approx(cast(list[float], case["expected"]), abs=_CI_ATOL)
