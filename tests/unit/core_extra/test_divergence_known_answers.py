"""Hand-computed KL, top-1 and NLL cases on tiny distributions."""

import dataclasses
import math

import pytest
import torch

from llm_quantization_quality_eval.core.scoring.divergence import (
    TAIL_FLOOR,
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

_ABS = 1e-9


def _pos(
    probs: tuple[float, ...], student: tuple[float, ...], student_max: float | None = None
) -> TokenPosition:
    logs = tuple(math.log(q) for q in student)
    top = max(logs) if student_max is None else student_max
    return TokenPosition(probs, logs, top)


def test_token_kl_of_two_cached_tokens_and_a_tail_matches_the_hand_value() -> None:
    position = _pos((0.5, 0.3), (0.4, 0.4))
    expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.4) + 0.2 * math.log(0.2 / 0.2)
    assert token_kl(position) == pytest.approx(expected, abs=_ABS)


def test_token_kl_with_a_full_distribution_has_no_tail_term() -> None:
    position = _pos((0.7, 0.2, 0.1), (0.5, 0.3, 0.2))
    expected = 0.7 * math.log(0.7 / 0.5) + 0.2 * math.log(0.2 / 0.3) + 0.1 * math.log(0.1 / 0.2)
    assert token_kl(position) == pytest.approx(expected, abs=_ABS)


def test_token_kl_tail_term_uses_the_student_tail_mass() -> None:
    position = _pos((0.5,), (0.25,))
    expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    assert token_kl(position) == pytest.approx(expected, abs=_ABS)


def test_token_kl_is_zero_for_identical_three_token_distributions() -> None:
    position = _pos((0.6, 0.3, 0.1), (0.6, 0.3, 0.1))
    assert token_kl(position) == pytest.approx(0.0, abs=_ABS)


def test_token_kl_ignores_zero_probability_teacher_slots() -> None:
    with_zero = _pos((0.6, 0.0, 0.4), (0.5, 0.25, 0.25))
    without = _pos((0.6, 0.4), (0.5, 0.25))
    # the student's mass on the dropped slot moves to its tail, so only the head terms agree
    head = 0.6 * math.log(0.6 / 0.5) + 0.4 * math.log(0.4 / 0.25)
    assert token_kl(with_zero) == pytest.approx(head, abs=_ABS)
    assert token_kl(without) > 0.0


def test_token_kl_floors_a_vanishing_student_tail_instead_of_diverging() -> None:
    position = _pos((0.5, 0.4), (0.5, 0.5))  # student tail is 0, teacher tail 0.1
    expected = 0.5 * math.log(1.0) + 0.4 * math.log(0.4 / 0.5) + 0.1 * math.log(0.1 / TAIL_FLOOR)
    assert token_kl(position) == pytest.approx(expected, abs=_ABS)


def test_token_kl_clamps_rounding_negative_to_zero() -> None:
    position = _pos((0.5, 0.5), (0.5, 0.5))
    assert token_kl(position) >= 0.0


@pytest.mark.parametrize(
    ("student", "student_max", "expected"),
    [
        ((0.6, 0.4), None, True),
        ((0.3, 0.7), None, False),
        ((0.5, 0.5), None, True),
        ((0.4, 0.3), math.log(0.6), False),
    ],
    ids=["agree", "disagree", "tie", "outside-vocab-token-wins"],
)
def test_token_top1_follows_the_teacher_argmax(
    student: tuple[float, ...], student_max: float | None, expected: bool
) -> None:
    assert token_top1(_pos((0.7, 0.3), student, student_max)) is expected


def test_meter_of_one_doc_matches_the_hand_mean() -> None:
    a = _pos((0.5, 0.5), (0.5, 0.5))
    b = _pos((0.5, 0.5), (0.25, 0.25))
    result = meter([[a, b]], low_mass_min=0.9)
    assert result.kl == pytest.approx(token_kl(b) / 2, abs=_ABS)
    assert (result.n_tokens, result.n_docs) == (2, 1)
    assert result.top1 == 1.0


def test_meter_counts_low_mass_positions() -> None:
    low = _pos((0.2,), (0.2,))
    high = _pos((0.95,), (0.95,))
    assert meter([[low, high]], low_mass_min=0.5).low_mass_share == 0.5


def test_meter_with_few_docs_returns_the_vacuous_interval() -> None:
    result = meter([[_pos((0.5,), (0.4,))]], low_mass_min=0.1)
    assert (result.kl_lo, result.kl_hi) == (0.0, math.inf)


def test_meter_skips_empty_docs_in_the_interval_lengths_but_counts_them() -> None:
    result = meter([[], [_pos((0.5,), (0.4,))], []], low_mass_min=0.1)
    assert (result.n_docs, result.n_tokens) == (3, 1)


def test_meter_with_thirty_docs_gives_a_finite_ordered_interval() -> None:
    docs = [[_pos((0.5, 0.3), (0.4 + 0.005 * i, 0.4))] for i in range(30)]
    result = meter(docs, low_mass_min=0.1)
    assert 0.0 <= result.kl_lo <= result.kl <= result.kl_hi < math.inf


def test_topk_of_keeps_the_largest_values_and_the_exact_tail() -> None:
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    cached = topk_of(probs.log(), 2)
    assert cached.ids.tolist() == [[0, 1]]
    assert cached.tail.item() == pytest.approx(0.2, abs=1e-6)


def test_topk_of_full_vocabulary_has_zero_tail() -> None:
    probs = torch.tensor([[0.5, 0.3, 0.2]])
    assert topk_of(probs.log(), 3).tail.item() == pytest.approx(0.0, abs=1e-6)


def test_topk_kl_matches_token_kl_on_a_hand_case() -> None:
    teacher = topk_of(torch.tensor([[0.5, 0.3, 0.2]]).log(), 2)
    student = torch.tensor([[0.4, 0.4, 0.2]]).log()
    kl, agree = topk_kl(teacher, student)
    expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.4) + 0.2 * math.log(0.2 / 0.2)
    assert kl.item() == pytest.approx(expected, abs=1e-6)
    assert agree.tolist() == [True]  # 0.4 ties 0.4 for the student max


def test_topk_kl_flags_top1_disagreement() -> None:
    teacher = topk_of(torch.tensor([[0.6, 0.3, 0.1]]).log(), 2)
    student = torch.tensor([[0.2, 0.5, 0.3]]).log()
    assert topk_kl(teacher, student)[1].tolist() == [False]


def test_full_kl_matches_the_hand_value() -> None:
    teacher = torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float64).log()
    student = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float64).log()
    expected = 0.7 * math.log(0.7 / 0.5) + 0.2 * math.log(0.2 / 0.3) + 0.1 * math.log(0.1 / 0.2)
    assert full_kl(teacher, student).item() == pytest.approx(expected, abs=_ABS)


def test_full_kl_is_asymmetric() -> None:
    p = torch.tensor([[0.9, 0.1]]).log()
    q = torch.tensor([[0.5, 0.5]]).log()
    assert full_kl(p, q).item() != pytest.approx(full_kl(q, p).item(), abs=1e-3)


def test_token_nll_matches_minus_log_probability_for_each_target() -> None:
    probs = torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.1, 0.8]], dtype=torch.float64)
    nll = token_nll(probs.log(), torch.tensor([1, 2]))
    assert nll.tolist() == pytest.approx([-math.log(0.25), -math.log(0.8)], abs=_ABS)
    assert nll.dtype == torch.float64


def test_same_top_is_true_when_the_teacher_top_ties_the_student_max() -> None:
    student = torch.tensor([[0.4, 0.4, 0.2]]).log()
    assert same_top(torch.tensor([1]), student).tolist() == [True]


@pytest.mark.parametrize(("teacher_top", "expected"), [(0, False), (2, True)])
def test_same_top_checks_the_given_id_against_the_student_argmax(
    teacher_top: int, expected: bool
) -> None:
    student = torch.tensor([[0.2, 0.3, 0.5]]).log()
    assert same_top(torch.tensor([teacher_top]), student).tolist() == [expected]


def test_chunked_topk_kl_concatenates_chunks_in_position_order() -> None:
    gen = torch.Generator().manual_seed(1)
    student = torch.log_softmax(torch.randn(5, 8, generator=gen), -1)
    teacher = topk_of(torch.log_softmax(torch.randn(5, 8, generator=gen), -1), 3)
    whole, _ = topk_kl(teacher, student)
    parts, _ = chunked_topk_kl(teacher, [student[:2], student[2:4], student[4:]])
    assert torch.allclose(whole, parts)


def test_cached_position_is_immutable() -> None:
    cached = CachedPosition(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1), torch.zeros(1))
    field = "ids"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(cached, field, torch.ones(1, 1, dtype=torch.long))


def test_kl_of_half_quarter_quarter_against_quarter_quarter_half_is_a_quarter_ln2() -> None:
    teacher = torch.tensor([[0.5, 0.25, 0.25]], dtype=torch.float64).log()
    student = torch.tensor([[0.25, 0.25, 0.5]], dtype=torch.float64).log()
    assert full_kl(teacher, student).item() == pytest.approx(0.1732868, abs=1e-7)
    assert full_kl(teacher, student).item() == pytest.approx(0.25 * math.log(2), abs=_ABS)


def test_token_kl_of_the_same_three_token_pair_is_a_quarter_ln2() -> None:
    position = _pos((0.5, 0.25, 0.25), (0.25, 0.25, 0.5), student_max=math.log(0.5))
    assert token_kl(position) == pytest.approx(0.25 * math.log(2), abs=_ABS)


def test_identical_distributions_have_exactly_zero_full_kl() -> None:
    dist = torch.tensor([[0.5, 0.25, 0.25]], dtype=torch.float64).log()
    assert full_kl(dist, dist).item() == 0.0


def test_top1_agreement_is_three_quarters_when_three_of_four_tokens_match() -> None:
    student = torch.tensor(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.6, 0.3, 0.1]]
    ).log()
    teacher_top1 = torch.tensor([0, 1, 2, 1])
    assert same_top(teacher_top1, student).float().mean().item() == 0.75


def test_meter_top1_is_three_quarters_when_three_of_four_positions_match() -> None:
    hit = _pos((0.6, 0.4), (0.7, 0.3))
    miss = _pos((0.6, 0.4), (0.3, 0.7))
    assert meter([[hit, hit, hit, miss]], low_mass_min=0.5).top1 == 0.75
