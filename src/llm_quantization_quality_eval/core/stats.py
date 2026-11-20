from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MeanCi, bootstrap_mean_ci

__all__ = [
    "delta_ppl",
    "paired_diff_ci",
    "quantiles",
    "reject_identical_arms",
    "times_floor",
]


def quantiles(values: torch.Tensor, qs: Sequence[float]) -> list[float]:
    """Linear-interpolated quantiles of `values` (numpy's default method; torch.quantile refuses
    inputs over 16M elements)."""
    flat = values.detach().double().flatten().numpy()
    if flat.size == 0:
        raise ValueError("quantiles of zero values")
    for q in qs:
        if not 0.0 <= q <= 1.0:
            raise ValueError(f"quantile {q} outside [0, 1]")
    found: NDArray[np.float64] = np.quantile(flat, list(qs), method="linear")
    return cast(list[float], found.tolist())


def paired_diff_ci(arm: NDArray[np.float64], base: NDArray[np.float64], seed: int) -> MeanCi:
    """Mean of arm - base per prompt with its BCa 95% CI; negative = the arm is closer to BF16."""
    if arm.shape != base.shape:
        raise ValueError(f"arm {arm.shape} and base {base.shape} must score the same prompts")
    return bootstrap_mean_ci(arm - base, seed=seed)


def times_floor(delta: float, floor: float) -> float:
    """A measured change in units of the noise floor; a floor of zero is a missing measurement."""
    if floor <= 0.0:
        raise ValueError(f"noise floor must be positive, got {floor}")
    return abs(delta) / floor


def delta_ppl(arm_mean_nll: float, ref_mean_nll: float) -> float:
    """Perplexity change from the two mean token NLLs; positive = the arm is worse."""
    return math.exp(arm_mean_nll) - math.exp(ref_mean_nll)


def reject_identical_arms(arm: NDArray[np.float64], base: NDArray[np.float64]) -> None:
    """A quantized arm that scores bit-identical to its reference is a wiring bug, not a result."""
    if arm.shape == base.shape and np.array_equal(arm, base):
        raise ValueError("arm and base scores are identical: the arm was never quantized")
