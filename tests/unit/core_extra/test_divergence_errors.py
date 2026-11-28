"""Boundary and error behaviour of the divergence arithmetic."""

import math

import pytest
import torch

from llm_quantization_quality_eval.core.scoring.divergence import (
    CachedPosition,
    TokenPosition,
    chunked_topk_kl,
    full_kl,
    meter,
    token_nll,
    topk_kl,
    topk_of,
)


def test_position_needs_at_least_one_cached_token() -> None:
    with pytest.raises(ValueError, match="at least one cached token"):
        _ = TokenPosition((), (), 0.0)


def test_position_refuses_length_mismatch() -> None:
    with pytest.raises(ValueError, match="2 teacher probs for 1 student"):
        _ = TokenPosition((0.5, 0.2), (-1.0,), -1.0)


@pytest.mark.parametrize(
    "probs", [(0.6, 0.6), (-0.1, 0.5), (1.5,)], ids=["sum>1", "negative", "single>1"]
)
def test_position_refuses_non_subdistributions(probs: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="not a sub-distribution"):
        _ = TokenPosition(probs, (-1.0,) * len(probs), 0.0)


def test_position_refuses_student_max_below_cached_logprob() -> None:
    with pytest.raises(ValueError, match="below a cached one"):
        _ = TokenPosition((0.5,), (-0.5,), -1.0)


def test_position_accepts_a_sum_within_float_slack() -> None:
    assert TokenPosition((0.5, 0.5 + 1e-7), (-1.0, -1.0), -1.0).captured_mass > 1.0


def test_position_captured_mass_is_the_sum() -> None:
    assert TokenPosition((0.25, 0.5), (-1.0, -1.0), -1.0).captured_mass == 0.75


def test_meter_refuses_no_docs() -> None:
    with pytest.raises(ValueError, match="no token positions"):
        _ = meter([], low_mass_min=0.1)


def test_meter_refuses_only_empty_docs() -> None:
    with pytest.raises(ValueError, match="no token positions"):
        _ = meter([[], []], low_mass_min=0.1)


def test_topk_kl_refuses_position_count_mismatch() -> None:
    teacher = topk_of(torch.log_softmax(torch.randn(4, 6), -1), 2)
    with pytest.raises(ValueError, match="4 positions, student 3"):
        _ = topk_kl(teacher, torch.log_softmax(torch.randn(3, 6), -1))


def test_topk_of_refuses_top_k_larger_than_vocab() -> None:
    with pytest.raises(RuntimeError, match="out of range"):
        _ = topk_of(torch.log_softmax(torch.randn(2, 4), -1), 5)


def test_topk_of_empty_positions_gives_empty_cache() -> None:
    cached = topk_of(torch.empty(0, 4), 2)
    assert cached.ids.shape == (0, 2)
    assert cached.tail.shape == (0,)


def test_chunked_refuses_when_chunks_cover_too_few_positions() -> None:
    lp = torch.log_softmax(torch.randn(4, 6), -1)
    with pytest.raises(ValueError, match="student chunks 2"):
        _ = chunked_topk_kl(topk_of(lp, 2), [lp[:2]])


def test_chunked_refuses_when_chunks_cover_too_many_positions() -> None:
    lp = torch.log_softmax(torch.randn(4, 6), -1)
    with pytest.raises(ValueError, match="positions"):
        _ = chunked_topk_kl(topk_of(lp[:2], 2), [lp[:2], lp[2:]])


def test_chunked_with_no_chunks_for_a_nonempty_cache_is_refused() -> None:
    lp = torch.log_softmax(torch.randn(2, 6), -1)
    with pytest.raises(ValueError, match="student chunks 0"):
        _ = chunked_topk_kl(topk_of(lp, 2), [])


def test_token_nll_refuses_target_count_mismatch() -> None:
    with pytest.raises(ValueError, match="3 positions, 2 targets"):
        _ = token_nll(torch.zeros(3, 4), torch.zeros(2, dtype=torch.long))


def test_token_nll_refuses_out_of_vocab_target() -> None:
    with pytest.raises(RuntimeError, match="out of bounds"):
        _ = token_nll(torch.zeros(1, 4), torch.tensor([4]))


def test_full_kl_refuses_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="differ"):
        _ = full_kl(torch.zeros(2, 4), torch.zeros(2, 5))


def test_full_kl_of_uniform_against_uniform_is_zero() -> None:
    uniform = torch.full((3, 5), 0.2).log()
    assert full_kl(uniform, uniform).tolist() == pytest.approx([0.0] * 3, abs=1e-12)


def test_full_kl_with_nan_input_propagates_nan() -> None:
    teacher = torch.log_softmax(torch.randn(1, 4), -1)
    student = teacher.clone()
    student[0, 0] = math.nan
    assert torch.isnan(full_kl(teacher, student)).all()


def test_topk_kl_with_infinite_student_logprob_on_a_cached_token_is_infinite() -> None:
    teacher = topk_of(torch.log_softmax(torch.randn(1, 4), -1), 2)
    student = torch.log_softmax(torch.randn(1, 4), -1)
    student[0, teacher.ids[0, 0]] = -math.inf
    kl, _ = topk_kl(teacher, student)
    assert kl.item() == math.inf


def test_cached_position_holds_shapes_it_was_given() -> None:
    ids = torch.zeros(3, 2, dtype=torch.long)
    cached = CachedPosition(ids, torch.zeros(3, 2), torch.zeros(3))
    assert cached.ids.shape == (3, 2)
