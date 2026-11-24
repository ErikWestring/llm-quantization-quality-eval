"""Hypothesis properties of core scoring: KL, top-1, tail mass, bootstrap CI."""

import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MIN_SUBSETS, bootstrap_mean_ci
from llm_quantization_quality_eval.core.scoring.divergence import (
    TokenPosition,
    full_kl,
    meter,
    same_top,
    token_kl,
    token_top1,
    topk_kl,
    topk_of,
)
from llm_quantization_quality_eval.core.stats import delta_ppl, quantiles, times_floor

_SETTINGS = settings(max_examples=40, deadline=None)


@st.composite
def _dist(draw: st.DrawFn, min_size: int = 2, max_size: int = 10) -> list[float]:
    raw = draw(st.lists(st.floats(0.01, 1.0), min_size=min_size, max_size=max_size))
    total = sum(raw)
    return [r / total for r in raw]


@st.composite
def _position(draw: st.DrawFn) -> TokenPosition:
    probs = draw(_dist())
    keep = draw(st.integers(1, len(probs)))
    head = tuple(probs[:keep])
    student = draw(_dist(min_size=len(probs), max_size=len(probs)))[:keep]
    logs = tuple(math.log(q) for q in student)
    return TokenPosition(head, logs, max(logs) + draw(st.floats(0.0, 2.0)))


@_SETTINGS
@given(position=_position())
def test_token_kl_is_non_negative(position: TokenPosition) -> None:
    assert token_kl(position) >= 0.0


@_SETTINGS
@given(probs=_dist())
def test_token_kl_of_a_distribution_against_itself_is_zero(probs: list[float]) -> None:
    logs = tuple(math.log(p) for p in probs)
    assert token_kl(TokenPosition(tuple(probs), logs, max(logs))) == pytest.approx(0.0, abs=1e-9)


@_SETTINGS
@given(probs=_dist())
def test_the_teacher_top_token_always_agrees_with_an_identical_student(probs: list[float]) -> None:
    logs = tuple(math.log(p) for p in probs)
    assert token_top1(TokenPosition(tuple(probs), logs, max(logs)))


@_SETTINGS
@given(probs=_dist(), keep=st.integers(1, 10))
def test_captured_mass_plus_tail_is_one(probs: list[float], keep: int) -> None:
    keep = min(keep, len(probs))
    cached = topk_of(torch.tensor([probs], dtype=torch.float64).log(), keep)
    mass = cached.logprobs.double().exp().sum().item()
    assert mass + cached.tail.item() == pytest.approx(1.0, abs=1e-6)


@_SETTINGS
@given(probs=_dist(), keep=st.integers(1, 10))
def test_topk_of_returns_the_largest_probabilities_in_descending_order(
    probs: list[float], keep: int
) -> None:
    keep = min(keep, len(probs))
    cached = topk_of(torch.tensor([probs], dtype=torch.float64).log(), keep)
    expected = sorted(probs, reverse=True)[:keep]
    assert cached.logprobs[0].double().exp().tolist() == pytest.approx(expected, abs=1e-6)


@_SETTINGS
@given(probs=_dist(), keep=st.integers(1, 10))
def test_the_tail_mass_is_never_negative(probs: list[float], keep: int) -> None:
    keep = min(keep, len(probs))
    assert topk_of(torch.tensor([probs]).log(), keep).tail.item() >= 0.0


@_SETTINGS
@given(seed=st.integers(0, 10_000), vocab=st.integers(2, 16), top_k=st.integers(1, 16))
def test_top1_agreement_is_a_fraction_between_zero_and_one(
    seed: int, vocab: int, top_k: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    teacher = topk_of(
        torch.log_softmax(torch.randn(6, vocab, generator=gen), -1), min(top_k, vocab)
    )
    student = torch.log_softmax(torch.randn(6, vocab, generator=gen), -1)
    agreement = topk_kl(teacher, student)[1].float().mean().item()
    assert 0.0 <= agreement <= 1.0


@_SETTINGS
@given(seed=st.integers(0, 10_000), vocab=st.integers(2, 16))
def test_top1_agreement_is_one_against_the_teacher_itself(seed: int, vocab: int) -> None:
    lp = torch.log_softmax(torch.randn(5, vocab, generator=torch.Generator().manual_seed(seed)), -1)
    assert same_top(lp.argmax(-1), lp).all()


@_SETTINGS
@given(seed=st.integers(0, 10_000), vocab=st.integers(3, 16), top_k=st.integers(1, 16))
def test_topk_kl_never_exceeds_the_full_vocabulary_kl_by_more_than_float_noise(
    seed: int, vocab: int, top_k: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    teacher_lp = torch.log_softmax(torch.randn(4, vocab, generator=gen).double(), -1)
    student_lp = torch.log_softmax(torch.randn(4, vocab, generator=gen).double(), -1)
    approx, _ = topk_kl(topk_of(teacher_lp, min(top_k, vocab)), student_lp)
    assert (approx <= full_kl(teacher_lp, student_lp) + 1e-6).all()


@_SETTINGS
@given(seed=st.integers(0, 10_000), vocab=st.integers(2, 12))
def test_full_vocabulary_cache_gives_the_exact_kl(seed: int, vocab: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    teacher_lp = torch.log_softmax(torch.randn(3, vocab, generator=gen), -1)
    student_lp = torch.log_softmax(torch.randn(3, vocab, generator=gen), -1)
    approx, _ = topk_kl(topk_of(teacher_lp, vocab), student_lp)
    assert approx.tolist() == pytest.approx(full_kl(teacher_lp, student_lp).tolist(), abs=1e-5)


@_SETTINGS
@given(positions=st.lists(_position(), min_size=1, max_size=8))
def test_meter_top1_and_low_mass_share_are_fractions(positions: list[TokenPosition]) -> None:
    result = meter([positions], low_mass_min=0.5)
    assert 0.0 <= result.top1 <= 1.0
    assert 0.0 <= result.low_mass_share <= 1.0
    assert result.kl >= 0.0


@_SETTINGS
@given(positions=st.lists(_position(), min_size=2, max_size=8), seed=st.integers(0, 99))
def test_meter_is_invariant_to_doc_order(positions: list[TokenPosition], seed: int) -> None:
    docs = [[p] for p in positions]
    shuffled = [docs[i] for i in np.random.default_rng(seed).permutation(len(docs))]
    a, b = meter(docs, 0.5), meter(shuffled, 0.5)
    assert a.kl == pytest.approx(b.kl, abs=1e-12)
    assert a.top1 == b.top1


@_SETTINGS
@given(positions=st.lists(_position(), min_size=1, max_size=5))
def test_meter_mean_kl_is_the_mean_of_token_kls(positions: list[TokenPosition]) -> None:
    expected = sum(token_kl(p) for p in positions) / len(positions)
    assert meter([positions], 0.5).kl == pytest.approx(expected, abs=1e-12)


_SAMPLES = st.lists(st.floats(-5.0, 5.0), min_size=MIN_SUBSETS, max_size=60)


_SPREAD = _SAMPLES.filter(lambda xs: max(xs) - min(xs) > 1e-3)


def test_ci_of_a_denormal_spread_sample_is_finite() -> None:
    values = np.array([0.0] * 29 + [5e-324])
    ci = bootstrap_mean_ci(values)
    assert math.isfinite(ci.low)


@settings(max_examples=15, deadline=None)
@given(values=_SPREAD)
def test_ci_always_contains_the_estimate(values: list[float]) -> None:
    ci = bootstrap_mean_ci(np.array(values))
    assert ci.low - 1e-9 <= ci.mean <= ci.high + 1e-9


@settings(max_examples=15, deadline=None)
@given(values=_SPREAD, seed=st.integers(0, 1000))
def test_ci_is_deterministic_for_any_seed(values: list[float], seed: int) -> None:
    array = np.array(values)
    assert bootstrap_mean_ci(array, seed=seed) == bootstrap_mean_ci(array, seed=seed)


@settings(max_examples=15, deadline=None)
@given(values=_SAMPLES, seed=st.integers(0, 1000))
def test_ci_estimate_is_permutation_invariant(values: list[float], seed: int) -> None:
    array = np.array(values)
    permuted = np.random.default_rng(seed).permutation(array)
    assert bootstrap_mean_ci(array).mean == pytest.approx(
        bootstrap_mean_ci(permuted).mean, abs=1e-9
    )


@settings(max_examples=8, deadline=None)
@given(seed=st.integers(0, 1000))
def test_ci_width_shrinks_when_windows_grow_tenfold(seed: int) -> None:
    rng = np.random.default_rng(seed)
    small = bootstrap_mean_ci(rng.normal(0, 1, 40))
    large = bootstrap_mean_ci(rng.normal(0, 1, 400))
    assert (large.high - large.low) < (small.high - small.low)


@_SETTINGS
@given(values=st.lists(st.floats(-1e3, 1e3), min_size=1, max_size=40), q=st.floats(0.0, 1.0))
def test_quantile_lies_between_min_and_max(values: list[float], q: float) -> None:
    result = quantiles(torch.tensor(values, dtype=torch.float64), [q])[0]
    assert min(values) - 1e-9 <= result <= max(values) + 1e-9


@_SETTINGS
@given(values=st.lists(st.floats(-1e3, 1e3), min_size=1, max_size=40))
def test_quantiles_are_monotone_in_q(values: list[float]) -> None:
    result = quantiles(torch.tensor(values, dtype=torch.float64), [0.1, 0.5, 0.9, 0.99])
    assert result == sorted(result)


@_SETTINGS
@given(a=st.floats(0.0, 5.0), b=st.floats(0.0, 5.0))
def test_delta_ppl_is_antisymmetric(a: float, b: float) -> None:
    assert delta_ppl(a, b) == pytest.approx(-delta_ppl(b, a), abs=1e-9)


@_SETTINGS
@given(delta=st.floats(-10, 10), floor=st.floats(1e-6, 10))
def test_times_floor_is_non_negative_and_sign_blind(delta: float, floor: float) -> None:
    assert times_floor(delta, floor) >= 0.0
    assert times_floor(delta, floor) == times_floor(-delta, floor)
