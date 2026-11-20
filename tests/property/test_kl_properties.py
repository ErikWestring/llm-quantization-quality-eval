import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_quantization_quality_eval.core.scoring.divergence import (
    chunked_topk_kl,
    full_kl,
    same_top,
    token_nll,
    topk_kl,
    topk_of,
)

_VOCAB = 12


@st.composite
def _logprobs(draw: st.DrawFn, positions: int = 5) -> torch.Tensor:
    seed = draw(st.integers(0, 10_000))
    scale = draw(st.floats(0.1, 5.0))
    logits = torch.randn(positions, _VOCAB, generator=torch.Generator().manual_seed(seed)) * scale
    return torch.log_softmax(logits.double(), dim=-1).float()


@settings(max_examples=40, deadline=None)
@given(teacher=_logprobs(), student=_logprobs())
def test_topk_kl_is_never_negative(teacher: torch.Tensor, student: torch.Tensor) -> None:
    kl, _ = topk_kl(topk_of(teacher, 4), student)
    assert bool((kl >= 0).all())


@settings(max_examples=40, deadline=None)
@given(dist=_logprobs())
def test_a_distribution_has_zero_divergence_from_itself(dist: torch.Tensor) -> None:
    kl, agree = topk_kl(topk_of(dist, 4), dist)
    assert float(kl.max()) < 1e-5
    assert bool(agree.all())


@settings(max_examples=40, deadline=None)
@given(teacher=_logprobs(), student=_logprobs())
def test_full_vocabulary_cache_matches_the_exact_kl(
    teacher: torch.Tensor, student: torch.Tensor
) -> None:
    kl, _ = topk_kl(topk_of(teacher, _VOCAB), student)
    assert kl.double().tolist() == pytest.approx(full_kl(teacher, student).tolist(), abs=1e-5)


@settings(max_examples=30, deadline=None)
@given(teacher=_logprobs(positions=7), student=_logprobs(positions=7))
def test_chunking_does_not_change_the_result(teacher: torch.Tensor, student: torch.Tensor) -> None:
    cached = topk_of(teacher, 4)
    whole, whole_agree = topk_kl(cached, student)
    parts, parts_agree = chunked_topk_kl(cached, [student[:3], student[3:]])
    assert parts.tolist() == pytest.approx(whole.tolist(), abs=1e-6)
    assert parts_agree.tolist() == whole_agree.tolist()


@settings(max_examples=30, deadline=None)
@given(student=_logprobs())
def test_same_top_counts_a_tied_argmax_as_agreement(student: torch.Tensor) -> None:
    top = student.argmax(-1)
    assert bool(same_top(top, student).all())
    worst = student.argmin(-1)
    ties = bool((student.argmin(-1) == student.argmax(-1)).any())
    assert ties or not bool(same_top(worst, student).any())


def test_token_nll_matches_minus_log_probability() -> None:
    logprobs = torch.log(torch.tensor([[0.5, 0.5], [0.25, 0.75]]))
    nll = token_nll(logprobs, torch.tensor([1, 0]))
    assert nll.tolist() == pytest.approx([-math.log(0.5), -math.log(0.25)])


def test_length_mismatches_are_refused() -> None:
    with pytest.raises(ValueError, match="targets"):
        _ = token_nll(torch.zeros(3, 2), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="differ"):
        _ = full_kl(torch.zeros(3, 2), torch.zeros(2, 2))
    with pytest.raises(ValueError, match="positions"):
        _ = topk_kl(topk_of(torch.zeros(3, 4), 2), torch.zeros(2, 4))
