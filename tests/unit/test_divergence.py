"""Unit tests for core.scoring.divergence: closed-form KL cases, refusals, and cross-checks."""

import math

import numpy as np
import pytest
import torch
from scipy.special import rel_entr

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MIN_SUBSETS
from llm_quantization_quality_eval.core.scoring.divergence import (
    CachedPosition,
    TokenPosition,
    chunked_topk_kl,
    full_kl,
    meter,
    same_top,
    token_kl,
    token_nll,
    token_top1,
    topk_kl,
    topk_of,
)

LN2 = math.log(2.0)


@pytest.mark.parametrize("seed", range(5))
def test_full_kl_matches_scipy_rel_entr(seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    teacher = torch.log_softmax(torch.randn(40, 257, generator=generator).double() * 3, -1)
    student = torch.log_softmax(torch.randn(40, 257, generator=generator).double() * 3, -1)
    want = rel_entr(teacher.exp().numpy(), student.exp().numpy()).sum(axis=1)
    np.testing.assert_allclose(full_kl(teacher, student).numpy(), want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("positions", [0, 1, 64, 65, 200])
def test_full_kl_per_chunk_equals_the_whole_window_reduction(positions: int) -> None:
    generator = torch.Generator().manual_seed(positions)
    teacher = torch.log_softmax(torch.randn(positions, 50, generator=generator), -1)
    student = torch.log_softmax(torch.randn(positions, 50, generator=generator), -1)
    p = teacher.double()
    whole = (p.exp() * (p - student.double())).sum(-1).clamp_min(0.0)
    got = full_kl(teacher, student)
    assert got.dtype == torch.float64
    assert torch.equal(got, whole)


def _pos(
    probs: tuple[float, ...], logprobs: tuple[float, ...], max_lp: float | None = None
) -> TokenPosition:
    return TokenPosition(probs, logprobs, max(logprobs) if max_lp is None else max_lp)


def _log_softmax(rows: int, vocab: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(rows, vocab, generator=gen, dtype=torch.float64), dim=-1)


# --- TokenPosition: refusals -------------------------------------------------------------------


def test_position_refuses_no_tokens() -> None:
    with pytest.raises(ValueError, match="at least one cached token"):
        _ = TokenPosition((), (), 0.0)


def test_position_refuses_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="2 teacher probs for 1 student"):
        _ = TokenPosition((0.5, 0.5), (-1.0,), -1.0)


def test_position_refuses_mass_above_one() -> None:
    with pytest.raises(ValueError, match="not a sub-distribution"):
        _ = _pos((0.7, 0.7), (-1.0, -1.0))


def test_position_refuses_negative_prob() -> None:
    with pytest.raises(ValueError, match="not a sub-distribution"):
        _ = _pos((1.2, -0.2), (-1.0, -1.0))


def test_position_refuses_student_max_below_a_cached_logprob() -> None:
    with pytest.raises(ValueError, match="below a cached one"):
        _ = TokenPosition((0.5,), (-0.5,), -2.0)


def test_captured_mass_is_the_sum_of_cached_probs() -> None:
    assert _pos((0.25, 0.5), (-1.0, -1.0)).captured_mass == pytest.approx(0.75)


# --- token_kl / token_top1 ---------------------------------------------------------------------


def test_identical_distributions_have_zero_kl() -> None:
    probs = (0.6, 0.4)
    assert token_kl(_pos(probs, tuple(math.log(p) for p in probs))) == pytest.approx(0.0, abs=1e-12)


def test_kl_matches_the_closed_form_without_a_tail() -> None:
    # teacher (.5, .5), student (.25, .25) plus .5 outside: sum .5 ln 2 twice, no teacher tail
    got = token_kl(_pos((0.5, 0.5), (math.log(0.25), math.log(0.25))))
    assert got == pytest.approx(LN2)


def test_kl_counts_the_tail_bucket() -> None:
    # teacher keeps .5 on one token and .5 in the tail; the student gives that token .25
    got = token_kl(_pos((0.5,), (math.log(0.25),)))
    expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    assert got == pytest.approx(expected)


def test_kl_is_never_negative() -> None:
    assert token_kl(_pos((0.5,), (math.log(0.5),))) >= 0.0


def test_top1_is_true_when_teacher_top_ties_the_student_max() -> None:
    assert token_top1(_pos((0.6, 0.4), (-0.5, -1.0), max_lp=-0.5))


def test_top1_is_false_when_the_student_prefers_another_token() -> None:
    assert not token_top1(_pos((0.6, 0.4), (-1.5, -1.0), max_lp=-0.2))


# --- meter -------------------------------------------------------------------------------------


def test_meter_refuses_no_positions() -> None:
    with pytest.raises(ValueError, match="no token positions"):
        _ = meter([[], []], low_mass_min=0.5)


def test_meter_with_too_few_docs_reports_a_vacuous_interval() -> None:
    doc = [_pos((0.5, 0.5), (math.log(0.25), math.log(0.25)))] * 3
    got = meter([doc, doc], low_mass_min=0.5)
    assert (got.n_docs, got.n_tokens) == (2, 6)
    assert got.kl == pytest.approx(LN2)
    assert (got.kl_lo, got.kl_hi) == (0.0, math.inf)


def test_meter_with_enough_docs_has_a_finite_interval_around_the_mean() -> None:
    docs = [
        [_pos((0.5, 0.5), (math.log(0.5 - 0.01 * i), math.log(0.5 - 0.01 * i)), max_lp=0.0)] * 2
        for i in range(MIN_SUBSETS + 5)
    ]
    got = meter(docs, low_mass_min=0.5)
    assert got.n_docs == MIN_SUBSETS + 5
    assert 0.0 <= got.kl_lo <= got.kl <= got.kl_hi < math.inf
    assert got.top1 == 0.0  # max_lp 0.0 beats every cached log-prob


def test_meter_low_mass_share_counts_positions_below_the_minimum() -> None:
    low = _pos((0.2,), (math.log(0.2),))
    high = _pos((0.9,), (math.log(0.9),))
    got = meter([[low, high, high, high]], low_mass_min=0.5)
    assert got.low_mass_share == pytest.approx(0.25)
    assert got.top1 == 1.0


# --- the vectorised torch path -----------------------------------------------------------------


def test_topk_of_keeps_the_largest_and_the_leftover_mass() -> None:
    logprobs = torch.log(torch.tensor([[0.5, 0.25, 0.125, 0.125]]))
    cached = topk_of(logprobs, 2)
    assert cached.ids.tolist() == [[0, 1]]
    assert cached.tail.item() == pytest.approx(0.25)


def test_topk_of_full_vocabulary_has_no_tail() -> None:
    cached = topk_of(_log_softmax(3, 5, seed=1), 5)
    assert cached.tail.max().item() == pytest.approx(0.0, abs=1e-6)


def test_topk_kl_matches_the_scalar_token_kl() -> None:
    teacher_lp = _log_softmax(4, 12, seed=2)
    student_lp = _log_softmax(4, 12, seed=3)
    cached = topk_of(teacher_lp, 5)
    kl, agree = topk_kl(cached, student_lp.float())
    for row in range(4):
        ids = cached.ids[row]
        position = TokenPosition(
            tuple(cached.logprobs[row].double().exp().tolist()),
            tuple(student_lp[row, ids].tolist()),
            float(student_lp[row].max()),
        )
        assert kl[row].item() == pytest.approx(token_kl(position), abs=1e-5)
        assert bool(agree[row]) == token_top1(position)


def test_topk_kl_is_zero_when_student_equals_teacher() -> None:
    lp = _log_softmax(3, 8, seed=4).float()
    kl, agree = topk_kl(topk_of(lp, 4), lp)
    assert kl.max().item() == pytest.approx(0.0, abs=1e-5)
    assert bool(agree.all())


def test_topk_kl_refuses_a_position_count_mismatch() -> None:
    cached = topk_of(_log_softmax(3, 8, seed=5).float(), 4)
    with pytest.raises(ValueError, match="3 positions, student 2"):
        _ = topk_kl(cached, _log_softmax(2, 8, seed=6).float())


def test_chunked_kl_equals_the_unchunked_kl() -> None:
    teacher = topk_of(_log_softmax(7, 10, seed=7).float(), 4)
    student = _log_softmax(7, 10, seed=8).float()
    want_kl, want_agree = topk_kl(teacher, student)
    got_kl, got_agree = chunked_topk_kl(teacher, iter([student[:3], student[3:5], student[5:]]))
    assert torch.allclose(got_kl, want_kl)
    assert torch.equal(got_agree, want_agree)


def test_chunked_kl_refuses_too_few_positions() -> None:
    teacher = topk_of(_log_softmax(5, 10, seed=9).float(), 4)
    student = _log_softmax(5, 10, seed=10).float()
    with pytest.raises(ValueError, match="student chunks 3"):
        _ = chunked_topk_kl(teacher, [student[:3]])


def test_chunked_kl_refuses_too_many_positions() -> None:
    teacher = topk_of(_log_softmax(3, 10, seed=11).float(), 4)
    student = _log_softmax(5, 10, seed=12).float()
    with pytest.raises(ValueError, match="positions"):
        _ = chunked_topk_kl(teacher, [student])


@pytest.mark.parametrize(
    ("student_probs", "expected"),
    [([0.1, 0.7, 0.2], True), ([0.7, 0.1, 0.2], True), ([0.1, 0.2, 0.7], False)],
)
def test_topk_agreement_does_not_count_a_tie_broken_teacher_id_as_truth(
    student_probs: list[float], expected: bool
) -> None:
    teacher = topk_of(torch.log(torch.tensor([[0.4, 0.4, 0.2]])), 2)  # ids 0 and 1 tie for the top
    _, agree = topk_kl(teacher, torch.log(torch.tensor([student_probs])))
    assert agree.tolist() == [expected]


def test_same_top_is_tie_aware() -> None:
    student = torch.log(torch.tensor([[0.4, 0.4, 0.2], [0.1, 0.3, 0.6]]))
    got = same_top(torch.tensor([1, 0]), student)
    assert got.tolist() == [True, False]


def test_token_nll_picks_the_target_logprob() -> None:
    lp = torch.log(torch.tensor([[0.5, 0.5], [0.25, 0.75]], dtype=torch.float64))
    got = token_nll(lp, torch.tensor([0, 1]))
    assert got.tolist() == pytest.approx([LN2, -math.log(0.75)])
    assert got.dtype == torch.float64


def test_token_nll_refuses_a_length_mismatch() -> None:
    with pytest.raises(ValueError, match="2 positions, 1 targets"):
        _ = token_nll(_log_softmax(2, 4, seed=13), torch.tensor([0]))


def test_full_kl_is_zero_on_equal_inputs_and_positive_otherwise() -> None:
    lp = _log_softmax(3, 6, seed=14)
    assert full_kl(lp, lp).abs().max().item() == pytest.approx(0.0, abs=1e-12)
    assert (full_kl(lp, _log_softmax(3, 6, seed=15)) > 0).all()


def test_full_kl_refuses_different_shapes() -> None:
    with pytest.raises(ValueError, match="differ"):
        _ = full_kl(_log_softmax(2, 6, seed=16), _log_softmax(2, 5, seed=17))


def test_topk_kl_over_the_whole_vocabulary_equals_full_kl() -> None:
    teacher_lp = _log_softmax(4, 9, seed=18).float()
    student_lp = _log_softmax(4, 9, seed=19).float()
    kl, _ = topk_kl(topk_of(teacher_lp, 9), student_lp)
    assert np.allclose(kl.numpy(), full_kl(teacher_lp, student_lp).numpy(), atol=1e-5)


def test_cached_position_is_a_plain_container() -> None:
    cached = topk_of(_log_softmax(2, 4, seed=20).float(), 2)
    assert isinstance(cached, CachedPosition)
    assert cached.ids.shape == cached.logprobs.shape == (2, 2)


def test_topk_kl_refuses_a_student_whose_vocabulary_lacks_a_teacher_token() -> None:
    teacher = topk_of(_log_softmax(3, 100, seed=21).float(), 8)
    outside = CachedPosition(teacher.ids.clone().fill_(95), teacher.logprobs, teacher.tail)
    student = _log_softmax(3, 90, seed=22).float()
    with pytest.raises(ValueError, match="outside the student's vocabulary of 90"):
        _ = topk_kl(outside, student)
