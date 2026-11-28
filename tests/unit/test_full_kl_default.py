"""Top-k KL is the default method, full-vocabulary KL is the opt-in exact one and matches the textbook."""

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from scipy.special import log_softmax
from scipy.stats import entropy

from llm_quantization_quality_eval.core.schema import Dtype, EvalProtocol, KlMethod
from llm_quantization_quality_eval.core.scoring.divergence import full_kl, topk_kl, topk_of


def _protocol(**extra: object) -> EvalProtocol:
    return EvalProtocol.model_validate(
        {"ctx": 8, "stride": 8, "tokens": 64, "top_k": 4, "dtype": Dtype.FP32, "seed": 0, **extra}
    )


def _logprobs(rows: int, vocab: int, seed: int, scale: float) -> np.ndarray:
    logits = np.random.default_rng(seed).normal(scale=scale, size=(rows, vocab))
    return log_softmax(logits, axis=-1)


def test_the_default_method_is_top_k_and_full_is_selectable() -> None:
    assert _protocol().kl_method is KlMethod.TOPK
    assert _protocol(kl_method="full").kl_method is KlMethod.FULL


def test_top_k_is_selectable_and_an_unknown_method_is_refused() -> None:
    assert _protocol(kl_method="topk").kl_method is KlMethod.TOPK
    with pytest.raises(ValidationError):
        _ = _protocol(kl_method="approx")


@pytest.mark.parametrize("rows", [1, 63, 64, 65, 200])
def test_full_kl_matches_scipy_on_every_row_across_chunk_boundaries(rows: int) -> None:
    teacher = _logprobs(rows, 512, seed=1, scale=3.0)
    student = teacher + _logprobs(rows, 512, seed=2, scale=0.3) * 0.05
    student = log_softmax(student, axis=-1)
    expected = np.array(
        [entropy(np.exp(p), np.exp(q)) for p, q in zip(teacher, student, strict=True)]
    )
    got = full_kl(torch.from_numpy(teacher).float(), torch.from_numpy(student).float())
    assert got.dtype == torch.float64
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-4, atol=1e-7)


def test_full_kl_of_a_distribution_against_itself_is_zero() -> None:
    same = torch.from_numpy(_logprobs(10, 256, seed=3, scale=2.0)).float()
    assert float(full_kl(same, same).abs().max()) == 0.0


def test_a_zero_mass_teacher_slot_adds_nothing_instead_of_nan() -> None:
    teacher = torch.log_softmax(torch.tensor([[0.0, float("-inf"), 1.0]]), dim=-1)
    student = torch.log_softmax(torch.tensor([[0.5, 0.2, 0.9]]), dim=-1)
    p = teacher[0, [0, 2]].double().numpy()
    q = student[0, [0, 2]].double().numpy()
    expected = float((np.exp(p) * (p - q)).sum())
    np.testing.assert_allclose(full_kl(teacher, student).numpy(), [expected], rtol=1e-5)


def test_top_k_never_exceeds_full_kl() -> None:
    """The top-k + tail bucket merges the tail, so by the log-sum inequality it is a lower bound."""
    teacher = torch.from_numpy(_logprobs(50, 1000, seed=4, scale=2.0)).float()
    student = torch.from_numpy(_logprobs(50, 1000, seed=5, scale=2.0)).float()
    exact = full_kl(teacher, student)
    approx, _ = topk_kl(topk_of(teacher, 16), student)
    assert bool((approx.double() <= exact + 1e-5).all())
    assert float(exact.mean()) > float(approx.double().mean())
